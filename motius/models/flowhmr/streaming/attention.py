"""Frame-causal FlowHMR network with the release's asymmetric attention bands.

A step consumes exactly one frame. The same projections handle vectorized
training, chunked inference and single-frame replay.
"""

import torch
from torch.nn import functional as F
from motius.models.flowhmr.network.mmdit.modulate_layers import modulate, apply_gate

HISTORY = 119
MOTION = 60
IMAGE = 15


def _phases(rotary, start, length, device):
    # All official FlowHMR layers use the same time scale. Share each chunk's
    # phase across layers and modalities, including after the pretrained table ends.
    if rotary.use_real and start + length <= rotary._freqs_cos.shape[0]:
        sl = slice(start, start + length)
        return rotary._freqs_cos[sl, ::2].float(), rotary._freqs_sin[sl, ::2].float()
    dim = rotary.num_feats
    base = rotary.temperature
    if rotary.theta_rescale_factor != 1:
        base *= rotary.theta_rescale_factor ** (dim / (dim - 2))
    freq = base ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim)
    pos = torch.arange(start, start + length, dtype=torch.float64, device=device)
    angles = (torch.outer(pos, freq) * rotary.interpolation_factor).float()
    return angles.cos(), angles.sin()


def _rope(x, phases):
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cosine, sine = phases
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2).to(x.dtype)


def _qkv_raw(qkv, heads, q_norm, k_norm):
    q, k, v = qkv.unflatten(-1, (3, heads, -1)).permute(2, 0, 3, 1, 4)
    return q_norm(q).to(v), k_norm(k).to(v), v


def _attend(motion, context, history, phases, dropout):
    mq_raw, mk_raw, mv = motion
    cq_raw, ck_raw, cv = context
    keys_raw = torch.stack((mk_raw, ck_raw), dim=3)
    values = torch.stack((mv, cv), dim=3)
    if history is not None:
        full_k_raw = torch.cat((history[0], keys_raw), dim=2)
        full_v = torch.cat((history[1], values), dim=2)
    else:
        full_k_raw = keys_raw
        full_v = values
    cos, sin, joint, visible = phases
    hist_len = full_k_raw.shape[2] - keys_raw.shape[2]
    # Apply fixed-window rolling relative RoPE [0 .. hist_len + cur_len - 1]
    # so long streams never extrapolate outside pretrained RoPE positions.
    full_k = _rope(full_k_raw, (cos[:, None, :], sin[:, None, :]))
    cur_phases = (cos[hist_len:], sin[hist_len:])
    mq = _rope(mq_raw, cur_phases)
    cq = _rope(cq_raw, cur_phases)
    all_k, all_v = full_k.flatten(2, 3), full_v.flatten(2, 3)
    motion_out = F.scaled_dot_product_attention(mq, all_k, all_v, attn_mask=joint, dropout_p=dropout)
    # The original FlowHMR conditioning branch cannot attend motion.
    ctx_out = F.scaled_dot_product_attention(
        cq, all_k[:, :, 1::2], all_v[:, :, 1::2], attn_mask=visible, dropout_p=dropout
    )
    return tuple(t.transpose(1, 2).flatten(2) for t in (motion_out, ctx_out)), (keys_raw, values)


def _double(block, motion, context, adapter, history, phases):
    def project(x, name):
        shift, scale, gate, shift2, scale2, gate2 = getattr(block, name + "_mod")(adapter).chunk(6, -1)
        h = modulate(getattr(block, name + "_norm1")(x), shift, scale)
        qkv = _qkv_raw(
            getattr(block, name + "_qkv")(h),
            block.num_heads,
            getattr(block, name + "_q_norm"),
            getattr(block, name + "_k_norm"),
        )
        return qkv, (gate, shift2, scale2, gate2)

    def finish(x, attended, name, modulation):
        gate, shift, scale, gate2 = modulation
        x = x + apply_gate(getattr(block, name + "_out_proj")(attended), gate)
        h = modulate(getattr(block, name + "_norm2")(x), shift, scale)
        return x + apply_gate(getattr(block, name + "_mlp")(h), gate2)

    m, m_mod = project(motion, "motion")
    c, c_mod = project(context, "text")
    (m_out, c_out), kv = _attend(m, c, history, phases, block.dropout if block.training else 0.0)
    return finish(motion, m_out, "motion", m_mod), finish(context, c_out, "text", c_mod), kv


def _single(block, motion, context, adapter, history, phases):
    if adapter.shape[1] > 1:
        adapter = torch.cat((adapter, adapter), dim=1)
    shift, scale, gate = block.modulation(adapter).chunk(3, dim=-1)
    x = torch.cat((motion, context), dim=1)
    h = modulate(block.norm(x), shift, scale)
    qkv, mlp = block.linear1(h).split((3 * block.feat_dim, block.mlp_hidden_dim), dim=-1)
    m, c = [_qkv_raw(v, block.num_heads, block.q_norm, block.k_norm) for v in qkv.chunk(2, dim=1)]
    outputs, kv = _attend(m, c, history, phases, block.dropout if block.training else 0.0)
    attended = torch.cat(outputs, dim=1)
    x = x + apply_gate(block.linear2(torch.cat((attended, block.mlp_act(mlp)), dim=-1)), gate)
    motion, context = x.chunk(2, dim=1)
    return motion, context, kv


def mask(valid, n, capacity):
    # Each query can use keys at t, t-1, ..., t-capacity. All masks use
    # True for visible keys, including the current observation.
    pos = torch.arange(valid.shape[1], device=valid.device)
    dt = pos[-n:, None] - pos[None]
    return ((dt >= 0) & (dt <= capacity))[None, None] & valid[:, None, None]


def refine(net, x, time, valid, history):
    n = x.shape[1]
    old = None if history is None else history[0]
    total = x if old is None else torch.cat([old, x], 1)
    # Keep the context embedding strictly causal as well as self attention.
    sums = F.pad(
        torch.cat([total.float(), torch.ones_like(total[..., :1]).float()], -1) * valid[..., None],
        (0, 0, 1, 0),
    ).cumsum(1)
    stop = torch.arange(total.shape[1] - n + 1, total.shape[1] + 1, device=x.device)
    pooled = sums[:, stop] - sums[:, (stop - HISTORY - 1).clamp_min(0)]
    avg = pooled[..., :-1] / pooled[..., -1:].clamp_min(1)
    c = net.context_encoder(avg) + embed(net, time)
    x = net.input_embedder(x)
    cache = [total[:, -HISTORY:]]
    allowed = mask(valid, n, HISTORY)
    for j, b in enumerate(net.individual_token_refiner.blocks):
        gate, gate2 = b.adaLN_modulation(c).chunk(2, -1)
        q, k, v = _qkv_raw(b.self_attn_qkv(b.norm1(x)), b.num_heads, b.self_attn_q_norm, b.self_attn_k_norm)
        if history is not None:
            k = torch.cat([history[1 + j][0], k], 2)
            v = torch.cat([history[1 + j][1], v], 2)
        cache.append((k[:, :, -HISTORY:], v[:, :, -HISTORY:]))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed).transpose(1, 2).flatten(2)
        x = x.float() + apply_gate(b.self_attn_proj(a), gate.float())
        x = x + apply_gate(b.mlp(b.norm2(x)).float(), gate2.float())
    return x, cache


def causal(net, x, feature, camera, time, valid, state=None, remember=False):
    n = x.shape[1]
    assert net.mask_mode == "narrowband_v2m" and net.narrowband_length == MOTION
    assert net.narrowband_tm_length == 0
    assert net.narrowband_tt_length in (None, IMAGE) and not net.insert_start_token
    assert not net.with_long_skip_connection
    assert feature.shape[:2] == camera.shape[:2] == x.shape[:2] == valid.shape
    if state is not None:
        old, refiner, layers = state
        valid = torch.cat([old, valid], 1)
    else:
        refiner = layers = None
    motion = net.input_encoder(x)
    context = net.ctxt_encoder["feature"](feature) + net.ctxt_encoder["camera_R"](camera)
    adapter = embed(net, time) + net.vtxt_encoder(x.new_zeros(x.shape[0], 1, net.vtxt_input_dim))
    context, updated = refine(net.text_refiner, context, time, valid, refiner)
    recent = valid[:, -(MOTION + n) :]
    visible = mask(recent, n, IMAGE)
    joint = torch.stack([mask(recent, n, MOTION), visible], -1).flatten(-2)
    rot = net.double_blocks[0].rotary_emb
    phases = (*_phases(rot, 0, recent.shape[1], x.device), joint, visible)
    current = []
    layer_index = 0
    for group, fn in [(net.double_blocks, _double), (net.single_blocks, _single)]:
        for b in group:
            hist = None if layers is None else layers[layer_index]
            layer_index += 1
            motion, context, kv = fn(b, motion, context, adapter, hist, phases)
            if remember:
                if hist is not None:
                    kv = tuple(torch.cat([h, k], 2) for h, k in zip(hist, kv))
                current.append(tuple(t[:, :, -MOTION:] for t in kv))
    pred = net.final_layer(motion, adapter).float()
    return pred, (valid[:, -HISTORY:], updated, current) if remember else None


def embed(net, t):
    if t.ndim == 1:
        return net.timestep_encoder(t)
    return net.timestep_encoder(t.flatten()).reshape(*t.shape, -1)

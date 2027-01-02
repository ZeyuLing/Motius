"""Small CPU regressions for PRISM training and sampling, no model downloads."""
import copy
import hashlib
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from motius.models.prism import PRISMBundle
from motius.models.prism.network import PrismTransformerMotionModel
from motius.models.prism.network.motion_rope import KT_SMPL22_V1
from motius.optimizers.v2m_muon import MatrixMuon
from motius.pipelines.prism.backend import PrismARPipeline, _blend_boundaries
from motius.runner.accelerate_runner import AccelerateRunner
from motius.trainers.prism import PrismTrainer


def tiny_model(positions=KT_SMPL22_V1):
    return PrismTransformerMotionModel(
        num_attention_heads=2, attention_head_dim=16, in_channels=4,
        out_channels=4, text_dim=8, freq_dim=16, ffn_dim=64, num_layers=1,
        joint_pos_mode="spectral_unified", kt_positions=positions,
    )


@pytest.mark.parametrize("legacy", [True, False])
def test_kt_roundtrip_no_eigensolve_on_reload(tmp_path, monkeypatch, legacy):
    digest = hashlib.sha256(np.asarray(KT_SMPL22_V1, dtype="<f4").tobytes())
    assert digest.hexdigest() == "93c110e29d4b1893feb0b7ca1fe4e8b29cfd2abd0b32c46346cd382ff1baf532"
    model = tiny_model(None if legacy else KT_SMPL22_V1)
    x = torch.zeros(1, 4, 3, 23)
    before = model.rope(x)
    model.save_pretrained(tmp_path)
    monkeypatch.setattr(np.linalg, "eigh", lambda *_: pytest.fail("unexpected eigensolve"))
    loaded = PrismTransformerMotionModel.from_pretrained(tmp_path).to(torch.bfloat16)
    assert loaded.rope.kt_positions == model.rope.kt_positions
    for original, reloaded in zip(before, loaded.rope(x.bfloat16())):
        torch.testing.assert_close(original, reloaded, atol=0, rtol=0)
    cos, sin = before
    torch.testing.assert_close(cos.square() + sin.square(), torch.ones_like(cos))
    assert torch.all(cos[:, ::23, :, 8:] == 1)
    assert torch.all(sin[:, ::23, :, 8:] == 0)


def test_muon_runner_groups_and_resume():
    cfg = runpy.run_path(str(Path(__file__).parents[1] / "configs/prism/train_prism.py"))
    bundle = PRISMBundle(training=True, load_model=False)
    bundle.transformer = tiny_model()
    bundle.vae = torch.nn.Linear(1, 1)
    bundle.text_encoder = torch.nn.Linear(1, 1)
    bundle._configure_training_modules()
    optimizers = AccelerateRunner._build_optimizers(cfg["optimizer"], bundle)
    assert isinstance(optimizers["muon"], MatrixMuon)
    assert isinstance(optimizers["adamw"], torch.optim.AdamW)
    groups = {k: set(opt.param_groups[0]["params"]) for k, opt in optimizers.items()}
    assert groups["muon"].isdisjoint(groups["adamw"])
    assert groups["muon"] | groups["adamw"] == set(bundle.trainable_parameters())
    assert all(p.ndim == 2 for p in groups["muon"])
    assert bundle.transformer.proj_out.weight in groups["adamw"]
    assert bundle.transformer.patch_embedding.weight in groups["adamw"]
    assert all(not p.requires_grad for p in bundle.vae.parameters())
    x = torch.randn(2, 4, 3, 23)
    context = torch.randn(2, 5, 8)
    t = torch.ones(2, 69) * 100
    mask = torch.ones(2, 3, 23)
    mask[0, -1] = 0
    pred = bundle.transformer(x, t, context, hidden_states_mask=mask)
    other = x.clone()
    other[0, :, -1] += 100
    changed = bundle.transformer(other, t, context, hidden_states_mask=mask)
    torch.testing.assert_close(pred[0, :, :-1], changed[0, :, :-1])
    pred.square().mean().backward()
    before = {p: p.detach().clone() for p in bundle.trainable_parameters()}
    for opt in optimizers.values():
        opt.step()
    for params in groups.values():
        assert any(not torch.equal(before[p], p) for p in params)
        assert all(torch.isfinite(p).all() for p in params)
    resumed = AccelerateRunner._build_optimizers(cfg["optimizer"], bundle)
    for key, opt in optimizers.items():
        resumed[key].load_state_dict(copy.deepcopy(opt.state_dict()))
        assert list(resumed[key].state) == list(opt.state)
        for param, state in opt.state.items():
            for field, value in state.items():
                torch.testing.assert_close(resumed[key].state[param][field], value)


def test_boundary_filter():
    ramp = torch.arange(40, dtype=torch.float32).view(1, -1, 1, 1).expand(2, -1, 23, 6)
    for signal in (ramp, torch.ones_like(ramp)):
        out = _blend_boundaries(signal, [1, 3, 20, 39])
        torch.testing.assert_close(out, signal, rtol=0, atol=1e-6)
    step = (ramp >= 20).float()
    out = _blend_boundaries(step, [20], protected_frames=20)
    assert torch.equal(out[:, :20], step[:, :20])
    assert (out[:, 20] < 1).all() and (out[:, 20] > 0).all()
    assert torch.equal(out[:, 25:], step[:, 25:])


def test_kafs_modes_isolation_and_tree():
    coeff = PrismARPipeline._kafs_coefficients
    state = torch.random.get_rng_state()
    random = coeff("random", "cpu")
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(random, coeff("random", "cpu"))
    assert coeff("custom", "cpu", [1] * 23) is None
    for bad in [[0] * 23, [1] * 22, [float("nan")] * 23, torch.ones(2, 23)]:
        with pytest.raises(ValueError):
            coeff("custom", "cpu", bad)
    tree = coeff("tree_depth", "cpu").flatten()
    legacy = coeff("depth_driven", "cpu").flatten()
    assert (~torch.isclose(tree, legacy)).sum() == 19
    assert tree[11] == tree[13] and tree[-1].item() == pytest.approx(0.85)


def test_shifted_euler_same_noise_prefix_and_steps():
    class Model(torch.nn.Module):
        config = SimpleNamespace(in_channels=4)
        dtype = torch.float32

        def forward(self, hidden_states, timestep, **kwargs):
            trace.append((hidden_states.clone(), timestep.clone()))
            return hidden_states * 0.125 + 0.25

    class Backend:
        vae_scale_factor_temporal = 4
        transformer = Model()
        transformer.register_parameter("dummy", torch.nn.Parameter(torch.ones(())))
        config = SimpleNamespace(expand_timesteps=True, is_causal=False)
        scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
        prepare_latents = PrismARPipeline.prepare_latents
        _kafs_coefficients = staticmethod(PrismARPipeline._kafs_coefficients)
        _kafs_alpha_map = _kafs_coefficients("depth_driven", "cpu")

        def encode_prompt_with_mask(self, **kwargs):
            return torch.zeros(1, 4, 8), None, None, None

        def encode_motion(self, motion):
            return motion

        def decode_motion(self, latents):
            return latents

    backend = Backend()
    prefix = torch.ones(1, 4, 2, 23)
    paths = {}
    for mode in ["none", "random", "uniform", "tree_depth", None, "depth_driven"]:
        trace = []
        out = PrismARPipeline.generate_single_segment(
            backend, prompt="walk", first_frame_motion=prefix, num_frames=17,
            guidance_scale=1, kafs_mode=mode, num_inference_steps=50,
            generator=torch.Generator().manual_seed(101),
        )
        assert len(trace) == 50
        assert all((ts[:, :46] == 0).all() for _, ts in trace)
        assert torch.equal(out[:, :, :2], prefix)
        assert torch.isfinite(out).all()
        paths[mode] = trace + [(out, out)]
    for mode in paths:
        assert torch.equal(paths[mode][0][0], paths["none"][0][0])
    for a, b in [("none", "uniform"), (None, "depth_driven")]:
        for step_a, step_b in zip(paths[a], paths[b]):
            assert all(torch.equal(x, y) for x, y in zip(step_a, step_b))
    assert not torch.equal(paths["none"][10][1], paths["tree_depth"][10][1])



@pytest.mark.parametrize("cached", [False, True])
def test_train_step_ignores_padding_and_previous_clip(cached):
    class Stub(PrismTrainer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.bundle = SimpleNamespace(
                transformer=tiny_model(),
                vae=SimpleNamespace(
                    config=SimpleNamespace(scale_factor_temporal=4, z_dim=4),
                    encode=self.encode_parameters,
                ),
                load_model=lambda: None,
                latent_sample_method="mode",
                predict_flow=self.forward_check,
            )
            self.processor = SimpleNamespace(normalize=lambda x: x)
            self.latents_mean = torch.zeros(1, 4, 1, 1)
            self.latents_std = torch.ones(1, 4, 1, 1)
            self.scheduler = FlowMatchEulerDiscreteScheduler(shift=5)
            self.scheduler.set_timesteps(50)
            self.max_text_length = 4
            self.translation_loss_weight = 0.5
            self.condition_num_frames = 1
            self.frame_condition_rate = 1
            self.prompt_drop_rate = 0
            self.log_channel_loss = self.use_fp16_autocast = False

        def encode_parameters(self, channels):
            # Observe the physical input after the shared training/calibration
            # preprocessing. The identity processor makes its values inspectable.
            motion = channels.flatten(2)
            assert not motion[:, 0, 3:6].any()
            assert not motion[:, 5:, 3:6].any()
            z = torch.full((1, 4, 3, 23), 2.0)
            z[:, :, 0] = -100  # prefix
            z[:, :, 2] = 100  # padding
            return torch.cat((z, torch.zeros_like(z)), dim=1)

        def encode_prompt_with_mask(self, *args, **kwargs):
            return embeds, mask

        def forward_check(self, **kwargs):
            text = kwargs["encoder_hidden_states"]
            assert (text[:, :2] == 1).all() and not text[:, 2:].any()
            return self.bundle.transformer(**kwargs)

    embeds, mask = torch.ones(1, 4, 8), torch.tensor([[1, 1, 0, 0]])
    batch = dict(motion=torch.ones(1, 9, 138), num_frames=[5], caption=["walk"])
    if cached:
        batch.update(t5_text_embeds=embeds, t5_text_mask=mask)
    result = Stub().train_step(batch)
    assert result["latent_norm_mean"] == 2
    assert result["latent_norm_std"] == 0
    assert torch.isfinite(result["loss"])
    assert batch["motion"].eq(1).all() and embeds.eq(1).all()


def test_pretrained_kt_override_on_old_config(tmp_path):
    import json
    model = tiny_model(None)
    model.save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    del config["kt_positions"]
    path.write_text(json.dumps(config))
    model = PrismTransformerMotionModel.from_pretrained(tmp_path, kt_positions=KT_SMPL22_V1)
    assert model.rope.kt_positions == KT_SMPL22_V1

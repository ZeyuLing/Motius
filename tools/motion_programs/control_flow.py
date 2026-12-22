"""Decode D/E control programs and sample a conditional Vicon73 flow.

Use a trusted model trained in the matching feature order. World coordinates
are Y-up metres sampled at 30 Hz. The rig is the output convention, not a
required input to sample(). Use compile_program only for motion inversion.
"""

import itertools
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation as R

I = np.array(
    [
        0,
        68,
        63,
        1,
        69,
        64,
        3,
        70,
        65,
        4,
        71,
        66,
        5,
        36,
        9,
        7,
        37,
        10,
        38,
        11,
        39,
        12,
        55,
        28,
    ]
)
p = np.array(
    [
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        4,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        12,
        17,
        18,
        19,
        20,
        17,
        22,
        23,
        24,
        25,
        12,
        27,
        28,
        29,
        30,
        27,
        32,
        33,
        34,
        4,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        39,
        44,
        45,
        46,
        47,
        44,
        49,
        50,
        51,
        52,
        39,
        54,
        55,
        56,
        57,
        54,
        59,
        60,
        61,
        0,
        63,
        64,
        65,
        66,
        0,
        68,
        69,
        70,
        71,
    ]
)
idx = np.arange(73)
digits = np.r_[13:36, 40:63]


def tr(a):
    return a.swapaxes(-1, -2)


def norm(a):
    return np.linalg.norm(a, axis=-1)


def mv(a, b):
    return (a @ b[..., None])[..., 0]


def unit(a):
    return a / np.maximum(1e-9, norm(a)[..., None])


def loc(g):
    l = g.copy()
    l[:, 1:] = tr(g[:, p[1:]]) @ g[:, 1:]
    return l


def fk(l, b, root):
    g = l.copy()
    x = np.empty(g.shape[:-1])
    x[:, 0] = root
    for j, h in enumerate(p[1:], 1):
        x[:, j] = x[:, h] + g[:, h] @ b[j]
        g[:, j] = g[:, h] @ l[:, j]
    return x, g


def ortho(g):
    u, _s, v = np.linalg.svd(g)
    return u @ v


def log(a):
    return R.from_matrix(a.reshape(-1, 3, 3)).as_rotvec().reshape(a.shape[:-1])


def exp(a):
    return R.from_rotvec(a.reshape(-1, 3)).as_matrix().reshape(a.shape + (3,))


ctrl = np.array([0, 4, 7, 38, 11, 39, 12, 69, 64, 70, 65, 71, 66])
orient = np.array([0, 4, 7, 39, 12, 70, 65])
axis = np.array([0, 0, 1, 2, 2, 1, 1])
sparse = I[:22]
core = np.setdiff1d(idx, digits)


def knots(t, ids, values):
    if len(ids) == 1:
        return np.broadcast_to(values[0], (len(t),) + values.shape[1:])
    return CubicSpline(ids, values, bc_type="natural")(t)


def basis(X, V):
    x = unit(V[:, 0])
    y = unit(np.cross(X[:, 1] - X[:, 0], x))
    z = unit(np.cross(x, y))
    return np.stack([x, y, z], -1)


def six(g):
    return g.swapaxes(-1, -2)[..., :2, :].reshape(*g.shape[:-2], 6)


def unsix(a):
    x = unit(a[..., :3])
    z = unit(np.cross(x, a[..., 3:]))
    return np.stack([x, np.cross(z, x), z], -1)


def compile_program(xyz, world, plan, *, with_hints=True, extended=False):
    """Build NPZ fields from a Vicon73 take and an externally chosen plan.

    extended=True uses int64 frame/millimetre indices, permits a single
    frame and removes the legacy six-pose budget.
    """
    xyz = np.asarray(xyz)
    if xyz.ndim != 3 or xyz.shape[1:] != (73, 3):
        raise ValueError("expected Vicon73 source")
    x = xyz[:, ctrl]
    g = np.asarray(world)
    n = len(x)
    if (
        x.shape != (n, 13, 3)
        or g.shape != (n, 73, 3, 3)
        or not (n >= 1 if extended else 2 <= n <= 32768)
    ):
        raise ValueError("expected T x 73 positions and world rotation matrices")
    storage = "i8" if extended else "i2"
    if not np.isfinite(x).all() or np.max(abs(x)) > (9e15 if extended else 32.767):
        raise ValueError("control points exceed the signed millimetre range")
    a = plan
    v = g[:, orient, :, axis].swapaxes(0, 1)
    if not np.allclose(norm(v), 1, atol=1e-4):
        raise ValueError("direction vectors must have unit length")
    for indices in [a["keys"], a["poses"], [a["focus"]]]:
        if not all(isinstance(i, (int, np.integer)) and 0 <= i < n for i in indices):
            raise ValueError("invalid frame")
    if not extended and not 1 <= len(a["poses"]) <= 6:
        raise ValueError("expected 1 to 6 pose frames")
    t = np.arange(n)
    h = np.array(sorted(set([0, n - 1, a["focus"]] + a["keys"])))

    def error(h):
        pred = knots(t, h, x[h])
        pv = unit(knots(t, h, v[h]))
        e = norm(pred - x)
        ed = norm(pv - v)
        return np.maximum(e.max(1) / 0.06, ed.max(1) / 0.34)

    # D refinement sees only 13 positions and 7 directions; no wrist orientations or full pose error.
    while True:
        val = error(h)
        val[h] = 0
        if val.max() <= 1:
            break
        h = np.sort(
            np.r_[
                h,
                [
                    i + val[i:j].argmax()
                    for i, j in itertools.pairwise(h)
                    if val[i:j].max() > 1
                ],
            ]
        )
    ids = np.array(sorted(set([a["focus"]] + a["poses"])))
    if not extended and len(ids) > 6:
        candidates = [i for i in range(len(ids)) if ids[i] != a["focus"]]
        drop = min(candidates, key=lambda i: min(abs(ids[i] - np.delete(ids, i))))
        ids = np.delete(ids, drop)
    pr = {
        "length": n,
        "keys": h.astype(storage),
        "xyz": np.rint(x[h] * 1000).astype(storage),
        "axes": np.rint(v[h] * 32767).astype("i2"),
        "relations": json.dumps(a["relations"]),
        "focus": a["focus"],
        "phases": json.dumps(a["phases"]),
        "intent": a["intent"],
    }

    if extended:
        pr["format_version"] = 2
    if with_hints:
        pr.update(
            pose_frames=ids.astype(storage),
            pose=np.rint(six(g[ids][:, sparse]) * 32767).astype("i2"),
        )
    return pr


def _nearest(t, keys):
    k = np.searchsorted(keys, t)
    return np.minimum(
        abs(keys[np.maximum(k - 1, 0)] - t), abs(t - keys[np.minimum(k, len(keys) - 1)])
    )


def _pose_filter(t, keys, q):
    # The sum of left and right exponential recurrences double counts the
    # observation at the current frame. Avoid allocating T x K distances.
    v = np.zeros((len(t), 133))
    v[keys, :132] = q.reshape(-1, 132)
    v[keys, 132] = 1
    a = [1, -np.exp(-1 / 9)]
    y = lfilter([1], a, v, axis=0) + lfilter([1], a, v[::-1], axis=0)[::-1] - v
    return (y[:, :132] / np.maximum(y[:, 132:], 1.0e-9)).reshape(-1, 22, 6)


def decode(path):
    with np.load(path) as z:
        n = int(z["length"])
        extended = int(z.get("format_version", 1)) == 2
        if not (n >= 1 if extended else 2 <= n <= 32768):
            raise ValueError("unsupported clip length")
        t = np.arange(n)
        h = z["keys"].astype(int)
        if (
            h.ndim != 1
            or len(h) < min(2, n)
            or h[0] != 0
            or h[-1] != n - 1
            or np.any(np.diff(h) <= 0)
        ):
            raise ValueError("expected increasing knots including both endpoints")
        X = knots(t, h, z["xyz"].astype(float) / 1000)
        V = unit(knots(t, h, z["axes"].astype(float) / 32767))
        B = basis(X, V)
        if not np.isfinite(B).all() or np.min(np.linalg.det(B)) < 0.999:
            raise ValueError("degenerate pelvis frame")
        rel = np.zeros((n, 5))
        beat = np.zeros((n, 4))
        for name, i, j in json.loads(str(z["relations"])):
            rel[i : j + 1, ["Lfoot", "Rfoot", "Lhand", "Rhand", "pair"].index(name)] = 1
        beat[:, 0] = np.exp(-abs(t - int(z["focus"])) / 5)
        phase_ids = np.array(
            sorted(i for i, _ in json.loads(str(z["phases"]))), dtype=int
        )
        if len(phase_ids):
            beat[:, 1] = np.exp(-_nearest(t, phase_ids) / 4)
        beat[h, 2] = 1
        i = np.searchsorted(h, t)
        beat[:, 3] = np.minimum(h[i] - t, t - h[np.maximum(i - 1, 0)]) / 8
        poses = np.zeros((n, 22, 6))
        m = np.zeros(n)
        keys = np.array([], int)
        hint = None
        if "pose_frames" in z:
            keys = z["pose_frames"].astype(int)
            if (
                keys.ndim != 1
                or not len(keys)
                or keys[0] < 0
                or keys[-1] >= n
                or np.any(np.diff(keys) <= 0)
            ):
                raise ValueError("expected increasing in-range hint frames")
            hint = unsix(z["pose"].astype(float) / 32767)
            q = six(tr(B[keys])[:, None] @ hint)
            if len(keys) > 6:
                poses = _pose_filter(t, keys, q)
            else:
                for j in range(len(keys)):
                    weight = np.exp(-abs(t - keys[j]) / 9)
                    poses += weight[:, None, None] * q[j]
                    m += weight
                poses /= np.maximum(m[:, None, None], 1.0e-9)
            m = np.exp(-_nearest(t, keys) / 10)
        Z = (X - X[:, :1]) @ B
        U = V @ B
        vel = mv(tr(B), np.gradient(X[:, 0], axis=0)) if n > 1 else np.zeros((1, 3))
        w = log(tr(B) @ np.roll(B, -1, 0))
        w[-1] = 0
        feat = np.c_[
            Z.reshape(n, -1) * 2,
            U.reshape(n, -1),
            vel * 10,
            w * 2,
            X[:, 0, 1],
            B[:, 1],
            rel,
            beat,
        ]
        feat = np.c_[feat, (poses * m[:, None, None]).reshape(n, -1), m]
        return {
            "X": X,
            "V": V,
            "B": B,
            "cond": feat.astype("f"),
            "rel": rel,
            "pose": hint,
            "pose_frames": keys,
            "h": h,
        }


def aim(a, b):
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    v = norm(c)
    dot = (a * b).sum(-1)
    alt = np.cross(a, np.eye(3)[np.argmin(abs(a), axis=-1)])
    ax = np.where((v < 1e-9)[..., None], alt, c)
    return exp(unit(ax) * np.arctan2(v, dot)[..., None])


def align(g, b, v):
    return aim(g @ b, v) @ g


def between(a, z, hint, r, s):
    # Nearest point to hint on the two-link solution circle.
    v = z - a
    u = unit(v)
    length = norm(v)
    d = length.clip(abs(r - s) + 1e-6, r + s - 1e-6)
    off = (d * d + r * r - s * s) / (2 * d)
    w = hint - a
    w -= u * (w * u).sum(-1, keepdims=True)
    w = np.where(
        (norm(w) < 1e-7)[:, None], np.cross(u, np.eye(3)[np.argmin(abs(u), axis=-1)]), w
    )
    return (
        a
        + off[:, None] * u
        + np.sqrt(np.maximum(0, r * r - off * off))[:, None] * unit(w)
    )


def unpack(pred, d):
    n = len(pred)
    a = unsix(pred.reshape(n, 73, 6))
    g = d["B"][:, None] @ a
    for j in digits:
        g[:, j] = g[:, p[j]] @ a[:, j]
    return g


def solve(raw, d, b):
    X, V = d["X"], d["V"]
    root = X[:, 0]
    g = raw.copy()
    len(g)
    # Reconcile observed single axes with the estimated rolls.
    for i, j in enumerate(orient):
        g[:, j] = align(g[:, j], np.eye(3)[axis[i]], V[:, i])
    for start, stop, source, target in [
        (0, 4, root, X[:, 1]),
        (4, 7, X[:, 1], X[:, 2]),
    ]:
        y = source + g[:, start] @ b[start + 1]
        diff = sum(g[:, i] @ b[i + 1] for i in range(start + 1, stop))
        g[:, start + 1 : stop] = aim(diff, target - y)[:, None] @ g[:, start + 1 : stop]
    x = source_positions(g, b, root)
    for i, (a, w) in enumerate([(68, 70), (63, 65)]):
        m = between(x[:, a], X[:, 9 + i], X[:, 7 + i], norm(b[a + 1]), norm(b[w]))
        g[:, a] = align(g[:, a], b[a + 1], m - x[:, a])
        g[:, a + 1] = align(g[:, a + 1], b[w], X[:, 9 + i] - m)
    for i, a in enumerate([36, 9]):
        A = x[:, a]
        W = X[:, 5 + i]
        r, s, v = map(norm, b[a + 1 : a + 4])
        E = W + unit(X[:, 3 + i] - W) * v
        L = norm(E - A).clip(abs(r - s) + 0.002, r + s - 0.002)
        E = between(A, W, E, L, v)
        H = between(A, E, x[:, a + 1], r, s)
        for j, tgt in [(a, H - A), (a + 1, E - H), (a + 2, W - E)]:
            g[:, j] = align(g[:, j], b[j + 1], tgt)
    # Preserve predicted local digit rotations after wrist reorientation.
    for j in [12, 39]:
        sl = slice(j + 1, j + 24)
        g[:, sl] = (g[:, j] @ tr(raw[:, j]))[:, None] @ raw[:, sl]
    return g


def source_positions(g, b, root):
    x = np.zeros(g.shape[:-1])
    x[:, 0] = root
    for i, j in enumerate(p[1:], 1):
        x[:, i] = x[:, j] + g[:, j] @ b[i]
    return x


def smooth(g, sigma=0.9):
    return unsix(gaussian_filter1d(six(g), sigma, axis=0, mode="nearest"))


def bridge(
    g,
    d,
    b,
):
    # Interpolate the *orientation prediction error* measured at sparse body hints.
    # Use local deltas and downweight very old hints. No reference finger samples.
    init = solve(g, d, b)
    if d["pose"] is None:
        return init
    t = np.arange(len(g))
    keys = d["pose_frames"]
    observed = tr(init[keys][:, sparse]) @ d["pose"]
    V = log(observed)
    a = init.copy()
    delta = np.zeros_like(g[:, :, :, 0])
    for part, i in enumerate(sparse):
        r = V[:, part]
        gap = np.min(abs(t[:, None] - keys[None]), 1)
        weight = np.exp(-gap / 14)
        u = np.stack([np.interp(t, keys, v) for v in r.T], 1)
        delta[:, i] = u * weight[:, None]
    a = a @ exp(delta)
    for j in [12, 39]:
        sl = slice(j + 1, j + 24)
        a[:, sl] = (a[:, j] @ tr(init[:, j]))[:, None] @ init[:, sl]
    out = solve(a, d, b)
    return out


# Approximate twist smoothing on independent axial joints. Keep the direction to the
# next joint fixed. Changes near rotations are measured in the moving parent frame.
axis_ids = np.array([9, 10, 11, 12, 36, 37, 38, 39, 63, 64, 65, 68, 69, 70])


def stable(g, b):
    g = g.copy()
    local = loc(g)
    spin = np.zeros((len(b), 3))
    for j in axis_ids:
        spin[j] = b[j + 1]
    spin[[12, 39]] = [0.0, 0.0, 1.0]
    axes = unit(spin[axis_ids])
    for _ in range(7):
        L = tr(g[:, p[axis_ids]]) @ g[:, axis_ids]
        W = log(tr(L[:-1]) @ L[1:])
        v = norm(W)
        gain = np.clip((v - 0.40) / 0.80, 0.0, 1.0) * 0.35
        dw = W * gain[..., None]
        v = np.zeros_like(L[..., 0])
        v[:-1] += dw
        v[1:] -= dw
        v = (v * axes).sum(-1, keepdims=True) * axes
        g[:, axis_ids] = g[:, axis_ids] @ exp(v)
    Q = local[:, digits].copy()
    for _ in range(4):
        dv = log(tr(Q[:-1]) @ Q[1:])
        w = np.clip((norm(dv) - 0.3) / 0.9, 0.0, 1.0) * 0.34
        dv *= w[..., None]
        v = np.zeros_like(Q[..., 0])
        v[:-1] += dv
        v[1:] -= dv
        Q = Q @ exp(v)
    for i, j in enumerate(digits):
        g[:, j] = g[:, p[j]] @ Q[:, i]
    return g


def finish(g, b, root):
    # Match the single-precision local motion export between generation and stabilization.
    return stable(
        ortho(fk(loc(g).astype("f").astype(float), b, root.astype("f"))[1]), b
    )


def context(c):
    # Channel order: current, symmetric neighborhood and finite temporal differences.
    n = len(c)
    t = np.arange(n)
    return np.c_[
        c,
        (c[(t + 1).clip(0, n - 1), :60] - c[(t - 1).clip(0, n - 1), :60]) * 2,
        (
            c[(t + 3).clip(0, n - 1), :60]
            + c[(t - 3).clip(0, n - 1), :60]
            - 2 * c[:, :60]
        ),
    ]


def build_flow():
    """Build the 438-state CPU flow. Torch is optional for control decoding."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)
            )

        def forward(self, x):
            return x + 0.5 * self.net(x)

    class Flow(nn.Module):
        def __init__(self):
            super().__init__()
            self.cond = nn.Linear(332, 256)
            self.state = nn.Linear(438, 256)
            self.time = nn.Linear(5, 256)
            self.net = nn.Sequential(
                Block(256),
                Block(256),
                Block(256),
                nn.LayerNorm(256),
                nn.Linear(256, 438),
            )

        def forward(self, x, t, c):
            phase = t * 3.14159
            return self.net(
                self.cond(c)
                + self.time(
                    torch.cat(
                        [
                            t,
                            phase.sin(),
                            phase.cos(),
                            (phase * 2).sin(),
                            (phase * 2).cos(),
                        ],
                        1,
                    )
                )
                + 0.4 * self.state(x)
            )

    return Flow()


def sample(program, checkpoint, rig, *, seed=None, steps=8, raw=False):
    """Return local rotations, FK positions, root track and rig metadata."""
    import torch

    if steps < 1:
        raise ValueError("steps must be positive")
    chk = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = build_flow()
    net.load_state_dict(chk["net"])
    net.eval()
    b = chk["bones"][rig].numpy()
    d = decode(program)
    with torch.no_grad():
        c = torch.from_numpy(context(d["cond"]))
        n = len(c)
        x = torch.zeros(n, 438)
        if seed is not None:
            x = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
        for i in range(steps):
            t = torch.full((n, 1), i / steps)
            goal = net(x, t, c)
            x = x + (goal - x) / (steps - i)
        g = unpack((x * chk["sig"] + chk["mean"]).numpy(), d)

    root = d["X"][:, 0]
    if not raw:
        g = finish(bridge(smooth(g), d, b), b, root)
    L = loc(g)
    x, G = fk(L, b, root)
    if not np.isfinite(x).all() or not np.allclose(G, g, rtol=0, atol=1e-5):
        raise ValueError("invalid decoded rotation")
    return {
        "local_rot": L.astype("f"),
        "xyz": x.astype("f"),
        "root": root.astype("f"),
        "parents": p.copy(),
        "offsets": b,
        "fps": 30,
    }

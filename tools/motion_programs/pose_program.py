"""Standalone executable. No original clip dependency during playback or editing."""

import json
import struct
import zlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.spatial.transform import Rotation as R


def norm(x):
    return np.linalg.norm(x, axis=-1)


def T(x):
    return x.swapaxes(-1, -2)


def mv(a, x):
    return (a @ x[..., None])[..., 0]


def fk(q, p, b, root):
    g = q.copy()
    y = np.empty(q.shape[:-1])
    y[:, 0] = root
    for i, h in enumerate(p[1:], 1):
        y[:, i] = y[:, h] + g[:, h] @ b[i]
        g[:, i] = g[:, h] @ q[:, i]
    return y, g


def drive(t, h, u, q):
    signs = np.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0)
    q = q.copy()
    q[1:] *= np.cumprod(signs, axis=0)[..., None]
    x = CubicSpline(h, np.c_[u, q.reshape(len(h), -1)], bc_type="natural")(t)
    a = x[:, 3:].reshape(-1, 4)
    return x[:, :3], R.from_quat(a).as_matrix().reshape(len(t), -1, 3, 3)


def pack(p, b, I, n, h, root, q, spec):
    """Bake local rotation and translation knots into a self-contained 30 Hz clip."""
    h = np.asarray(h)
    if (
        h.ndim != 1
        or h.dtype.kind not in "iu"
        or len(h) < 2
        or h[0] != 0
        or h[-1] != n - 1
        or np.any(np.diff(h.astype(int)) <= 0)
    ):
        raise ValueError("Invalid pose indices")
    if (
        not 24 <= len(p) <= 256
        or not n * len(p) <= 1000000
        or b.shape != (len(p), 3)
        or root.shape != (n, 3)
        or q.shape != (n, len(p), 4)
        or I.shape != (24,)
        or not np.allclose(norm(q[h]), 1, atol=1e-4)
    ):
        raise ValueError("Invalid skeleton or tracks")
    meta = {
        "format": "AstraPose1",
        "fps": 30,
        "T": n,
        "J": len(p),
        "knots": list(map(int, h)),
        "program": spec,
    }
    head = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
    # Unit quaternions stored as signed int16 xyzw. Both dense and sparse share quantization.
    Q = q[h].copy()
    Q[Q[..., 3] < 0] *= -1
    raw = (
        struct.pack("<I", len(head))
        + head
        + p.astype("<i2").tobytes()
        + I.astype("<i2").tobytes()
        + b.astype("<f4").tobytes()
        + root[h].astype("<f4").tobytes()
        + np.rint(Q * 32767).astype("<i2").transpose(1, 2, 0).tobytes()
    )
    return zlib.compress(raw, 9)


def read(buf):
    """Decode skeleton, program metadata and knots without loading an external rig."""
    decoder = zlib.decompressobj()
    raw = decoder.decompress(buf, 16 * 1024 * 1024)
    if len(raw) < 4 or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid or oversized pose stream")
    size = struct.unpack_from("<I", raw)[0]
    meta = json.loads(raw[4 : 4 + size])
    off = 4 + size
    j = meta["J"]
    n = meta["T"]
    h = np.array(meta["knots"])
    m = len(h)
    if (
        meta.get("format") != "AstraPose1"
        or meta["fps"] != 30
        or type(j) != int
        or type(n) != int
        or not 24 <= j <= 256
        or not 2 <= n <= 1000000 // j
        or h.ndim != 1
        or h.dtype.kind not in "iu"
        or not 2 <= m <= n
    ):
        raise ValueError("Invalid pose metadata")

    def take(dtype, *shape):
        nonlocal off
        v = np.frombuffer(
            raw, dtype=dtype, offset=off, count=int(np.prod(shape))
        ).reshape(*shape)
        off += v.nbytes
        return v

    p = take("<i2", j).astype(int)
    I = take("<i2", 24).astype(int)
    b = take("<f4", j, 3).astype(float)
    root = take("<f4", m, 3).astype(float)
    q = take("<i2", j, 4, m).transpose(2, 0, 1).astype(float) / 32767
    if (
        off != len(raw)
        or h[-1] != n - 1
        or h[0] != 0
        or np.any(np.diff(h.astype(int)) <= 0)
        or p[0] != -1
        or np.any(p[1:] < 0)
        or np.any(p[1:] >= np.arange(1, j))
        or np.any(I < 0)
        or np.any(I >= j)
        or len(np.unique(I)) != 24
        or not np.isfinite(b).all()
        or not np.isfinite(root).all()
        or not np.allclose(norm(q), 1, atol=0.0002)
    ):
        raise ValueError("Invalid pose stream")
    return meta, p, b, I, h, root, q


def edit_clock(n, e, amount):
    t = np.arange(n, dtype=float)
    l, c, r = [e[k] for k in ["start", "focus", "end"]]
    if not (
        all(type(i) == int for i in [l, c, r])
        and 0 <= l < c < r < n
        and r - c >= 2
        and 0 <= amount <= 0.6
    ):
        raise ValueError("Invalid edit range")
    mid = c + max(1, round(amount * min(r - c, c - l))) if amount else c
    x = (t >= l) & (t <= r)
    t[x] = CubicHermiteSpline([l, mid, r], [l, c, r], [1, 1, 1])(t[x])
    if not np.all(np.diff(t) > 0):
        raise ValueError("Nonmonotonic edit clock")
    return t, mid


def play(buf, amount=0, angle=0, slow=0):
    """Delay a labeled event, steer the upper subtree or extend the clip in frames."""
    meta, p, b, I, h, root, q = read(buf)
    n = meta["T"]
    t = np.arange(n)
    mark = -1
    if (
        type(slow) != int
        or slow < 0
        or (n + slow) * len(p) > 1000000
        or not np.isfinite(angle)
    ):
        raise ValueError("Invalid edit size")
    if amount or angle or slow:
        if "edit" not in meta["program"]:
            raise ValueError("Missing event window")
        e = meta["program"]["edit"]
        l, c, r = [e[k] for k in ["start", "focus", "end"]]
        t, mark = edit_clock(n, e, amount)
        if slow:
            # Add time concentrated around the event. Playback remains uniformly sampled.
            a = np.arange(n)
            v = np.clip((a - l) / (r - l), 0, 1)
            y = a + int(slow) * (v * v * (3 - 2 * v))
            t = np.interp(np.arange(n + int(slow)), y, t)
            mark = int(np.argmin(abs(t - c)))
    u, rot = drive(t, h, root, q)
    if angle:
        # Yaw the whole upper subtree about its first spine joint, keeping leg tracks.
        up = I[3]
        if p[up] != 0:
            raise ValueError("Spine root must be attached to pelvis")
        w = np.clip(np.where(t <= c, (t - l) / (c - l), (r - t) / (r - c)), 0, 1)
        spin = R.from_euler(
            "y", (angle * w * w * (3 - 2 * w))[:, None], degrees=True
        ).as_matrix()
        idx = w > 0
        rot[idx, up] = T(rot[idx, 0]) @ spin[idx] @ rot[idx, 0] @ rot[idx, up]
    xyz, g = fk(rot, p, b, u)
    return {
        "xyz": xyz,
        "g": g,
        "local": rot,
        "root": u,
        "parents": p,
        "offsets": b,
        "body": I,
        "time": t,
        "focus": mark,
        "knots": h,
    }


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("file", type=Path)
    cli.add_argument("--delay", type=float, default=0)
    cli.add_argument("--turn", type=float, default=0)
    cli.add_argument("--extra-frames", type=int, default=0)
    cli.add_argument("--out", default="motion.npz")
    a = cli.parse_args()
    buf = a.file.read_bytes()
    print(json.dumps(read(buf)[0], indent=1))
    np.savez_compressed(a.out, **play(buf, a.delay, a.turn, a.extra_frames), fps=30)

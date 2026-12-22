"""Compose Body24 motion from curves, rigid frames and time-windowed point bindings."""

import numpy as np
from scipy.spatial.transform import Rotation

from scene import P, curve, execute, mv, norm, rot


def vec(x):
    v = np.asarray(x, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite vector of length three")
    return v


def check(track, n):
    a = np.asarray(track, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != 4
        or not 1 <= len(a) <= n
        or not np.isfinite(a).all()
    ):
        raise ValueError("Invalid [frame,x,y,z] track")
    t = a[:, 0]
    if t[0] < 0 or t[-1] >= n or np.any(np.diff(t) <= 0) or np.any(t % 1):
        raise ValueError("Expected increasing integer frames in range")
    return len(a)


def poses(root, channels, offsets, parents=P):
    """Forward kinematics for any fixed skeleton in parent-first order."""
    parents = np.asarray(parents)
    offsets = np.asarray(offsets, dtype=float)
    if (
        parents.ndim != 1
        or not len(parents)
        or parents.dtype.kind not in "iu"
        or parents[0] != -1
        or np.any(parents[1:] < 0)
        or np.any(parents[1:] >= np.arange(1, len(parents)))
    ):
        raise ValueError("Expected one root and parent-first indices")
    if offsets.shape != (len(parents), 3) or not np.isfinite(offsets).all():
        raise ValueError("Invalid rest offsets")
    q = np.array(channels, dtype=float, copy=True)
    root = np.array(root, dtype=float, copy=True)
    if (
        q.shape != (len(root), len(parents), 3, 3)
        or root.shape != (len(root), 3)
        or not np.isfinite(root).all()
    ):
        raise ValueError("Bad pose shape")
    if not np.allclose(q.swapaxes(-1, -2) @ q, np.eye(3), atol=1e-5) or not np.allclose(
        np.linalg.det(q), 1, atol=1e-5
    ):
        raise ValueError("Expected proper rotations")
    xyz = np.empty(q.shape[:-1])
    g = q.copy()
    xyz[:, 0] = root
    for i, h in enumerate(parents[1:], 1):
        xyz[:, i] = xyz[:, h] + g[:, h] @ offsets[i]
        g[:, i] = g[:, h] @ q[:, i]
    return {"root": root, "xyz": xyz, "local_rot": q, "global_rot": g}


def splice(base, source, joints, offsets, parents=P, *, space="local"):
    """Copy joint rotations in local or world space on a shared rig and clock."""
    ids = np.asarray(joints)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any((ids < 0) | (ids >= len(parents)))
    ):
        raise ValueError("Invalid joint indices")
    q = base["local_rot"].copy()
    if q.shape != source["local_rot"].shape:
        raise ValueError("Clips must share the same clock")
    if space == "local":
        q[:, ids] = source["local_rot"][:, ids]
    elif space == "world":
        g = poses(source["root"], source["local_rot"], offsets, parents)["global_rot"]
        current = poses(base["root"], q, offsets, parents)["global_rot"]
        current[:, ids] = g[:, ids]
        q[:, 0] = current[:, 0]
        q[:, 1:] = current[:, np.asarray(parents)[1:]].swapaxes(-1, -2) @ current[:, 1:]
    else:
        raise ValueError("Unknown rotation space")
    return poses(base["root"], q, offsets, parents)


def transforms(spec, root, H, wrist=None):
    """Resolve dependencies in program order. Wrist descendants are post-IK only."""
    n = len(root)
    f = np.arange(n)
    eye = np.broadcast_to(np.eye(3), (n, 3, 3))
    result = {"world": (np.zeros_like(root), eye), "pelvis": (root, H)}
    pending = {"L", "R"}
    if wrist is not None:
        result.update(L=(wrist[:, 0], eye), R=(wrist[:, 1], eye))
        pending.clear()
    for x in spec["frames"]:
        key = x["id"]
        par = x["parent"]
        if not isinstance(key, str) or not key or key in result or key in pending:
            raise ValueError("Invalid or duplicate frame name")
        if par in pending:
            pending.add(key)
            continue
        if par not in result:
            raise ValueError("Frame parent must precede child")
        p, r = result[par]
        local = Rotation.from_euler("xyz", curve(f, x["r"]), degrees=True).as_matrix()
        result[key] = (p + mv(r, curve(f, x["p"])), r @ local)
    return result


def bindings(pins, frames, n):
    slots = {}
    t = np.arange(n)
    for pin in pins:
        h = pin["hand"]
        i, j = pin["span"]
        if (
            h not in ("L", "R")
            or type(i) != int
            or type(j) != int
            or not 0 <= i <= j < n
        ):
            raise ValueError("Invalid pin")
        if pin["to"] not in frames:
            raise ValueError("Missing target or cyclic wrist dependency")
        p, r = frames[pin["to"]]
        goal = p + r @ vec(pin["at"])
        active, w, target, _ = slots.setdefault(
            h, (np.zeros(n, bool), np.zeros(n), np.zeros((n, 3)), None)
        )
        d = np.clip(np.maximum(i - t, t - j) / 4, 0, 1)
        use = d < 1
        if np.any(w[use] > 0):
            raise ValueError("Overlapping pin windows or blends")
        active[use] = d[use] == 0
        w[use] = 1 - d[use] ** 2 * (3 - 2 * d[use])
        target[use] = goal[use]
    return slots


def render(spec, n, offsets):
    if np.shape(offsets) != (24, 3) or not np.isfinite(offsets).all():
        raise ValueError("Expected finite Body24 offsets")
    if type(n) != int or not 0 < n <= 36000:
        raise ValueError("Invalid duration")
    keys = {"root", "body", "feet", "arms", "tilt", "poles"}
    if len(spec["frames"]) > 128 or len(spec["pins"]) > 1024:
        raise ValueError("Too many scene entries")
    if spec.keys() - keys - {"frames", "pins", "intent"}:
        raise ValueError("Unexpected field")
    if (
        len(spec["feet"]) != 2
        or len(spec["arms"]) != 2
        or set(spec.get("poles", {})) - {"L", "R"}
    ):
        raise ValueError("Expected left and right tracks")
    tracks = [
        spec["root"],
        spec["body"],
        *spec["feet"],
        *spec["arms"],
        *spec.get("poles", {}).values(),
    ]
    if "tilt" in spec:
        tracks.append(spec["tilt"])
    for x in spec["frames"]:
        if "size" in x and (vec(x["size"]) <= 0).any():
            raise ValueError("Non-positive box dimensions")
        tracks.extend([x["p"], x["r"]])
    counts = [check(row, n) for row in tracks]
    prog = {k: spec[k] for k in keys if k in spec}
    prog.update(objects={}, links=[], frames=n)

    def bind(root, H):
        return bindings(spec["pins"], transforms(spec, root, H), n)

    m = execute(prog, offsets, bind=bind)
    H = rot(1, curve(np.arange(n), spec["body"])[:, 0])
    frames = transforms(spec, m["root"], H, m["xyz"][:, 20:22])
    m.update(
        transforms=frames,
        keys=sum(counts),
        budget=sum(counts) <= 100 and max(counts) <= 24,
    )
    m["errors"] = []
    for pin in spec["pins"]:
        p, r = frames[pin["to"]]
        i, j = pin["span"]
        actual = m["xyz"][:, 20 + "LR".index(pin["hand"])]
        m["errors"].append(
            float(norm(actual - (p + r @ vec(pin["at"])))[i : j + 1].max())
        )
    return m

"""Execute sparse scene programs in metres, degrees and inclusive frame ranges (Y up)."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

P = np.array(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
)
I = np.eye(3)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(1e-12, norm(x)[..., None])


def mv(r, v):
    return (r @ v[..., None])[..., 0]


def tr(x):
    return x.swapaxes(-1, -2)


def rot(axis, degrees):
    return Rotation.from_rotvec(
        np.radians(np.asarray(degrees))[..., None] * I[axis]
    ).as_matrix()


def aim(a, b):
    a, b = np.broadcast_arrays(unit(a), unit(b))
    v = np.cross(a, b)
    axis = np.where(
        (norm(v) < 1e-9)[..., None], np.cross(a, I[np.argmin(abs(a), axis=-1)]), v
    )
    return Rotation.from_rotvec(
        unit(axis) * np.arctan2(norm(v), (a * b).sum(-1))[..., None]
    ).as_matrix()


def curve(f, keys, ease=False):
    k = np.array(keys, float)
    t = k[:, 0]
    if not np.all(np.isfinite(k)) or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid knots")
    if len(t) == 1:
        return np.tile(k[0, 1:], (len(f), 1))
    x = np.clip(f, t[0], t[-1])
    if not ease:
        # Endpoint holds have zero velocity.
        return PchipInterpolator(
            np.r_[t[0] - 1, t, t[-1] + 1], np.vstack([k[0, 1:], k[:, 1:], k[-1, 1:]])
        )(x)
    i = np.clip(np.searchsorted(t, x) - 1, 0, len(t) - 2)
    u = ((x - t[i]) / (t[i + 1] - t[i]))[:, None]
    return k[i, 1:] + (k[i + 1, 1:] - k[i, 1:]) * u * u * (3 - 2 * u)


def fk(root, local, b):
    g = local.copy()
    j = np.empty(g.shape[:-1])
    j[:, 0] = root
    for i, h in enumerate(P[1:], 1):
        j[:, i] = j[:, h] + g[:, h] @ b[i]
        g[:, i] = g[:, h] @ local[:, i]
    return j, g


def constraints(program):
    """Compile object transforms and anchors independently from the IK."""
    f = np.arange(program["frames"])
    root = curve(f, program["root"])
    objects = {}
    for name, o in program["objects"].items():
        if o["type"] == "hinge":
            if o["radius"] <= 0:
                raise ValueError("Invalid radius")
            R = rot(1, curve(f, o["yaw"], not o.get("smooth_yaw"))[:, 0])
            center = np.tile(np.array(o["pivot"], float), (len(f), 1))
            offset = curve(f, o["latch"], True) * I[1] - I[0] * o["radius"]
            anchors = {"lever": center + mv(R, offset)}
        elif o["type"] == "box":
            if "grip_range" in o:
                lo, hi = o["grip_range"]
                if not -o["size"][2] / 2 <= lo <= o["grip_z"] <= hi <= o["size"][2] / 2:
                    raise ValueError("Invalid grip range")
            if abs(o["grip_z"]) > o["size"][2] / 2 or min(o["size"]) <= 0:
                raise ValueError("Invalid box")
            y, r = curve(f, o["angles"]).T
            R = rot(1, y) @ rot(2, r)
            center = (
                root
                + curve(f, o["offset"])
                + R @ np.array([0.0, 0.0, o.get("center_z", 0.0)])
            )
            anchors = {
                side: center + R @ np.array([sign * o["size"][0] / 2, 0, o["grip_z"]])
                for side, sign in [("L", 1), ("R", -1)]
            }
        else:
            raise ValueError("Unknown object")
        objects[name] = (center, R, anchors)
    bindings = {}
    for link in program["links"]:
        hand, name, anchor, kind = (
            link["hand"],
            link["object"],
            link["anchor"],
            link["kind"],
        )
        if hand not in ("L", "R") or hand in bindings or kind not in ("point", "rigid"):
            raise ValueError("Unsupported or conflicting contact")
        _, R, A = objects[name]
        a, z = link["frames"]
        if not 0 <= a <= z < len(f):
            raise ValueError("Invalid contact interval")
        active = (f >= a) & (f <= z)
        u = np.clip(np.maximum(a - f, f - z) / max(1, link.get("blend", 10)), 0, 1)
        weight = 1 - u * u * (3 - 2 * u)
        grip = None
        if kind == "rigid":
            grip = (
                R
                @ Rotation.from_euler("xyz", link["grip_xyz"], degrees=True).as_matrix()
            )
        bindings[hand] = (active, weight, A[anchor], grip)
    return objects, bindings


def smooth_extra(x, sigma):
    """Smooth nonnegative upper envelope without cutting through a reach bound."""
    y = x.copy()
    for _ in range(5):
        s = gaussian_filter1d(y, sigma, mode="nearest")
        y = s + np.maximum(0, x - s)
    return y


def two_bone(origin, target, hint, u, v, reference):
    n = unit(target - origin)
    n = np.where((norm(n) < 0.5)[:, None], -I[1], n)
    a, b = norm(u), norm(v)
    d = norm(target - origin).clip(abs(a - b) + 1e-6, a + b - 1e-6)
    l = (a * a - b * b + d * d) / (2 * d)
    pole = hint - n * (hint * n).sum(1)[:, None]
    pole = np.where(
        (norm(pole) < 1e-7)[:, None], np.cross(n, I[np.argmin(abs(n), 1)]), pole
    )
    # Use neighbouring bending planes to regularise the pole near singularities.
    pole = gaussian_filter1d(unit(pole), 1.65, axis=0, mode="nearest")
    pole -= n * (n * pole).sum(1)[:, None]
    pole = np.where(
        (norm(pole) < 1e-7)[:, None], np.cross(n, I[np.argmin(abs(n), 1)]), pole
    )
    h = unit(pole) * np.sqrt(np.maximum(0, a * a - l * l))[:, None] + l[:, None] * n
    return (
        aim(reference, h) @ aim(u, reference),
        aim(reference, d[:, None] * n - h) @ aim(v, reference),
        d[:, None] * n - h,
    )


def execute(program, b, assist="full", *, bind=None):
    objects, links = constraints(program)
    f = np.arange(program["frames"])
    n = len(f)
    root = curve(f, program["root"])
    yaw, pitch, twist = curve(f, program["body"]).T
    H = rot(1, yaw)
    B = I[:, [1, 2, 0]]
    g = np.tile(I, (n, 24, 1, 1))
    pelvis, roll, side = curve(f, program.get("tilt", [[0, 0, 0, 0]])).T
    g[:, 0] = H @ rot(2, -side) @ rot(0, pelvis) @ B
    j = np.zeros((n, 24, 3))
    feet = [curve(f, keys) for keys in program["feet"]]
    # Solve the root height bound implied by the two ankle trajectories.
    upper = root[:, 1].copy()
    for k in range(2):
        delta = root + g[:, 0] @ b[1 + k] - feet[k]
        max_y = np.sqrt(
            np.maximum(
                0,
                (norm(b[4 + k]) + norm(b[7 + k]) - 0.003) ** 2
                - (delta[:, ::2] ** 2).sum(1),
            )
        )
        upper = np.minimum(upper, root[:, 1] - delta[:, 1] + max_y)
    drop = smooth_extra(root[:, 1] - upper, 2)
    root[:, 1] -= drop
    j[:, 0] = root
    if bind is not None:
        if links:
            raise ValueError("Cannot combine two wrist solvers")
        links = bind(root, H)
    for k in range(2):
        j[:, 1 + k] = root + g[:, 0] @ b[1 + k]
        g[:, 1 + k], g[:, 4 + k], _ = two_bone(
            j[:, 1 + k], feet[k], H @ [0.1 * (-1) ** k, 0, 1], b[4 + k], b[7 + k], -I[1]
        )
        foot_heading = curve(f, program.get("foot_yaw", [[0, yaw[0], yaw[0]]]))[:, k]
        g[:, 7 + k] = rot(1, foot_heading) @ aim(b[10 + k], [0.1 * (-1) ** k, -0.36, 1])
        g[:, 10 + k] = g[:, 7 + k]
    swings = [np.tile(I, (n, 1, 1)) for _ in range(2)]

    def upper_body(extra):
        for i, t in [(3, 1 / 3), (6, 2 / 3), (9, 1), (12, 1), (15, 1)]:
            g[:, i] = (
                H
                @ rot(1, twist * t)
                @ rot(2, -roll * t - side * (1 - t))
                @ rot(0, pitch * t + pelvis * (1 - t) + extra)
                @ B
            )
        for k in range(2):
            g[:, 13 + k] = (
                g[:, 9]
                @ B.T
                @ swings[k]
                @ aim(I[0] * (-1) ** k, [(-1) ** k, -0.05, -0.25])
            )
        for i in [3, 6, 9, 12, 13, 14, 15, 16, 17]:
            j[:, i] = j[:, P[i]] + g[:, P[i]] @ b[i]

    upper_body(0)
    goal = []
    for k, hand in enumerate("LR"):
        free = root + mv(H, curve(f, program["arms"][k]))
        if hand in links:
            _, weight, target, _ = links[hand]
            free += weight[:, None] * (target - free)
        goal.append(free)
    lean = np.zeros(n)
    if assist and links:
        # Find the nearest feasible forward bend per sample. Keep pelvis and feet fixed.
        def deficit():
            return np.maximum.reduce(
                [
                    np.where(
                        links[h][1] > 0,
                        norm(goal[k] - j[:, 16 + k])
                        - norm(b[18 + k])
                        - norm(b[20 + k])
                        + 0.012,
                        0.0,
                    )
                    for k, h in enumerate("LR")
                    if h in links
                ]
            )

        # Share long reaches with the clavicles before asking the spine to bend.
        if assist == "full":
            for k, hand in enumerate("LR"):
                if hand not in links:
                    continue
                base = j[:, 13 + k]
                v = j[:, 16 + k] - base
                direction = goal[k] - base
                reach = norm(b[18 + k]) + norm(b[20 + k]) - 0.012
                angle = np.arccos((unit(v) * unit(direction)).sum(1).clip(-1, 1))
                a = norm(v)
                d = np.maximum(1e-7, norm(direction))
                limit = np.arccos(
                    ((a * a + d * d - reach * reach) / (2 * a * d)).clip(-1, 1)
                )
                amount = np.where(
                    links[hand][1] > 0, np.clip(angle - limit, 0, np.radians(38)), 0
                )
                amount = gaussian_filter1d(smooth_extra(amount, 3), 1.5)
                axis = unit(np.cross(v, direction))
                chest = g[:, 9] @ B.T
                swings[k] = (
                    tr(chest)
                    @ Rotation.from_rotvec(axis * amount[:, None]).as_matrix()
                    @ chest
                )
            upper_body(0)
        gap = deficit()
        for alpha in np.arange(0.5, 32.1, 0.5):
            if gap.max() <= 0:
                break
            upper_body(alpha)
            err = deficit()
            use = (gap > 0) & (err < gap)
            lean[use] = alpha
            gap[use] = err[use]
        lean = gaussian_filter1d(smooth_extra(lean, 3), 1.5)
        upper_body(lean)
    for k, hand in enumerate("LR"):
        hints = program.get("poles", {}).get(hand, [[0, 0.9 * (-1) ** k, -0.55, -1]])
        u, v, w = 16 + k, 18 + k, 20 + k
        g[:, u], g[:, v], fore = two_bone(
            j[:, u], goal[k], mv(H, curve(f, hints)), b[v], b[w], H[:, :, 0] * (-1) ** k
        )
        g[:, w] = aim(mv(g[:, v], np.tile(b[22 + k], (n, 1))), fore) @ g[:, v]
        if hand in links and links[hand][3] is not None:
            _, weight, _, grip = links[hand]
            rel = Rotation.from_matrix(tr(g[:, w]) @ grip).as_rotvec()
            g[:, w] = g[:, w] @ Rotation.from_rotvec(weight[:, None] * rel).as_matrix()
        g[:, w + 2] = g[:, w]
    local = g.copy()
    local[:, 1:] = tr(g[:, P[1:]]) @ g[:, 1:]
    xyz, _ = fk(root, local, b)
    return dict(
        local_rot=local,
        root=root,
        xyz=xyz,
        lean=lean,
        drop=drop,
        feet=np.stack(feet, 1),
        **{
            name: np.concatenate([R, c[:, :, None]], 2)
            for name, (c, R, _) in objects.items()
        },
    )


def evaluate(program, motion, b):
    # Only trust the root and local rotations. Rebuild all endpoints with FK.
    xyz, g = fk(motion["root"], motion["local_rot"], b)
    objects, links = constraints(program)
    errors = {}
    for name, (center, R, _) in objects.items():
        if not np.allclose(
            motion[name], np.concatenate([R, center[:, :, None]], 2), atol=1e-7, rtol=0
        ):
            raise ValueError("Object track disagrees with program")
    for k, h in enumerate("LR"):
        if h in links:
            active, _, target, grip = links[h]
            e = norm(xyz[:, 20 + k] - target)[active] * 1000
            errors[h] = {
                "mean_mm": float(e.mean()),
                "max_mm": float(e.max()),
                "bad_frames": int(sum(e > 1)),
                "count": len(e),
            }
            if grip is not None:
                errors[h]["max_deg"] = float(
                    np.degrees(
                        Rotation.from_matrix(
                            tr(grip[active]) @ g[active, 20 + k]
                        ).magnitude()
                    ).max()
                )
    return errors

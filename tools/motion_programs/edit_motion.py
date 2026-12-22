"""Reference-based editing on the Vicon73 hierarchy. Metres, seconds, Y up."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from scene import aim, mv, norm, rot, smooth_extra, tr, two_bone


def program(asset, speed=1.0):
    return {
        "source": asset,
        "keep": {
            "subtree": "Spine",
            "frame": "travel",
            "clock": "source",
            "fingers": "local",
            "face": "if_present",
        },
        "replace": {
            "layer": "locomotion",
            "op": "walk",
            "speed": speed,
            "heading": 0.0,
            "step_hz": 2.0,
            "phase": 0.4,
        },
        "solve": {"stance": "stick", "waist_budget_deg": 40.0},
    }


def fk73(root, g, p, b):
    j = np.empty(g.shape[:-1])
    j[:, 0] = root
    for i, h in enumerate(p[1:], 1):
        j[:, i] = j[:, h] + g[:, h] @ b[i]
    return j


def load_source(path):
    with np.load(path) as d:
        j = d["xyz"]
        g = d["g"]
        p = d["parents"]
        body = d["body"]
        t = d["times"]
        face = d["face"].copy() if "face" in d else None
    if len(p) != 73 or not np.array_equal(
        body,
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
        ],
    ):
        raise ValueError("Expected Vicon73")
    if (
        len(t) < 2
        or not np.isfinite(j).all()
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or not np.all(np.isfinite(g))
        or len(j) != len(t)
    ):
        raise ValueError("Invalid motion")
    b = np.vstack(
        [np.zeros(3), np.median(mv(tr(g[:, p[1:]]), j[:, 1:] - j[:, p[1:]]), 0)]
    )
    if norm(fk73(j[:, 0], g, p, b)[:, 1:63] - j[:, 1:63]).max() > 1.0e-4:
        raise ValueError("Non-rigid protected subtree")
    return {"xyz": j, "g": g, "p": p, "body": body, "t": t, "b": b, "face": face}


def apply_channels(track, clock, override=None):
    """An absent optional channel stays absent. A sparse override owns only its interval."""
    if track is not None and (
        track.ndim != 2 or len(track) != len(clock) or not np.all(np.isfinite(track))
    ):
        raise ValueError("Invalid auxiliary track")
    if override is None:
        return None if track is None else track.copy()
    if track is None:
        raise ValueError("No channel layout supplied")
    k = override["channel"]
    knots = np.array(override["keys"], float)
    if (
        knots.ndim != 2
        or knots.shape[1] != 2
        or len(knots) < 2
        or np.any(np.diff(knots[:, 0]) <= 0)
        or k < 0
        or k >= track.shape[1]
        or not np.isfinite(knots).all()
    ):
        raise ValueError("Invalid curve")
    active = (clock >= knots[0, 0]) & (clock <= knots[-1, 0])
    dst = track.copy()
    dst[active, k] = np.interp(clock[active], *knots.T)
    return dst


def edit_digits(spec, local, t):
    """Apply explicit local rotations in a finger branch released from preservation."""
    if "finger_curve" not in spec:
        return
    ctrl = spec["finger_curve"]
    i = ctrl["joint"]
    if i not in (*range(13, 36), *range(40, 63)) or ctrl["axis"] not in (0, 1, 2):
        raise ValueError("Finger curve cannot own the wrist or another body joint")
    degrees = apply_channels(
        np.zeros((len(t), 1)), t, {"channel": 0, "keys": ctrl["keys"]}
    )[:, 0]
    local[:, i] = local[:, i] @ rot(ctrl["axis"], degrees)


def targets(t, v, hz, phase):
    # Two alternating world-space supports. A smooth swing connects successive contacts.
    q = (t - t[0]) * hz + phase
    feet = []
    holds = []
    for sign, start in [(1, 0), (-1, 1)]:
        u = (q - start) % 2
        z = (q - u + 0.58 - phase) * v / hz
        w = np.clip((u - 1.16) / 0.84, 0, 1)
        toes = z + 2 * v / hz * w * w * (3 - 2 * w)
        feet.append(
            np.column_stack(
                [
                    np.full_like(t, 0.112 * sign),
                    0.077 + 0.112 * np.sin(np.pi * w) ** 2,
                    toes,
                ]
            )
        )
        holds.append(u <= 1.16)
    return np.stack(feet, 1), np.stack(holds, 1), q


def compose(spec, d, mode="preserve"):
    keep = spec["keep"]
    a = spec["replace"]
    solve = spec["solve"]
    if (
        keep
        != {
            "subtree": "Spine",
            "frame": "travel",
            "clock": "source",
            "fingers": "local",
            "face": "if_present",
        }
        or a["op"] != "walk"
        or a["layer"] != "locomotion"
        or solve["stance"] != "stick"
    ):
        raise ValueError("Unsupported edit")
    if solve["waist_budget_deg"] < 0 or solve["waist_budget_deg"] > 90:
        raise ValueError("Invalid waist budget")
    if mode not in ["local", "preserve"]:
        raise ValueError("Unknown baseline")
    v = a["speed"]
    hz = a["step_hz"]
    t = d["t"]
    g = d["g"].copy()
    b = d["b"]
    p = d["p"]
    if not np.isfinite([a["phase"], a["heading"], solve["waist_budget_deg"]]).all():
        raise ValueError("Invalid parameters")
    if not (0.1 <= v <= 1.5 and 1.6 <= hz <= 2.6):
        raise ValueError("Outside supported walk parameters")
    H = rot(1, a["heading"])
    feet, stance, q = targets(t, v, hz, a["phase"])
    x = 0.038 * np.cos(np.pi * (q - 0.55))
    y = 0.858 - 0.022 * np.cos(2 * np.pi * (q - 0.08))
    z = v * (t - t[0])
    root = np.column_stack([x, y, z])
    # In this rig the pelvis local axes are right, forward, up.
    neutral = np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]])
    walk = rot(1, 6 * np.cos(q * np.pi)) @ neutral
    # Distribute the seam correction over time, respecting a per-frame rotation budget.
    # Work on SO(3) directly to avoid Euler angle jumps during a spin.
    pelvis = walk.copy()
    for _ in range(12):
        delta = Rotation.from_matrix(g[:, 0] @ tr(pelvis)).as_rotvec()
        alpha = np.minimum(
            1, np.radians(solve["waist_budget_deg"]) / np.maximum(norm(delta), 1e-8)
        )
        pelvis = Rotation.from_rotvec(-delta * alpha[:, None]).as_matrix() @ g[:, 0]
        if _ == 11:
            break
        avg = gaussian_filter1d(pelvis, 1.8, axis=0, mode="nearest") + 0.12 * walk
        u, _, vt = np.linalg.svd(avg)
        u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
        pelvis = u @ vt
    if mode == "local":
        g[:, 1:63] = (pelvis @ tr(g[:, 0]))[:, None] @ g[:, 1:63]
    g[:, 0] = pelvis
    cap = y.copy()
    for k, hip in enumerate([68, 63]):
        delta = root + pelvis @ b[hip] - feet[:, k]
        reach = norm(b[hip + 1]) + norm(b[hip + 2]) - 0.016
        cap = np.minimum(
            cap,
            y
            - delta[:, 1]
            + np.sqrt(np.maximum(0, reach**2 - norm(delta[:, ::2]) ** 2)),
        )
    root[:, 1] -= smooth_extra(y - cap, 2.0)
    for k, hip in enumerate([68, 63]):
        hint = np.tile([0.18 * (-1) ** k, 0.0, 1.0], (len(t), 1))
        upper, lower, _ = two_bone(
            root + pelvis @ b[hip],
            feet[:, k],
            hint,
            b[hip + 1],
            b[hip + 2],
            np.array([0.0, -1.0, 0.0]),
        )
        g[:, hip] = upper @ aim([0, -1, 0], b[hip + 1]) @ neutral
        g[:, hip + 1] = lower @ aim([0, -1, 0], b[hip + 2]) @ neutral
        g[:, hip + 2 : hip + 5] = rot(1, 6 * (-1) ** k) @ rot(0, 19) @ neutral
    root = root @ H.T
    g = H @ g
    local = g.copy()
    local[:, 1:] = tr(g[:, p[1:]]) @ g[:, 1:]
    edit_digits(spec, local, t)
    aux = apply_channels(d.get("face"), t, spec.get("expression"))
    return dict(
        root=root,
        local_rot=local,
        times=t.copy(),
        stance=stance,
        anchors=feet @ H.T,
        **({} if aux is None else {"face": aux}),
    )


def decode(m, d):
    g = m["local_rot"].copy()
    p = d["p"]
    for i, h in enumerate(p[1:], 1):
        g[:, i] = g[:, h] @ g[:, i]
    return fk73(m["root"], g, p, d["b"]), g


def geodesic(a, b):
    return np.degrees(
        Rotation.from_matrix((tr(a) @ b).reshape(-1, 3, 3)).magnitude()
    ).reshape(a.shape[:-2])


def evaluate_edit(spec, m, d):
    j, g = decode(m, d)
    s = d["xyz"]
    p = d["p"]
    old = d["g"]
    assert np.array_equal(m["times"], d["t"])
    H = rot(1, spec["replace"]["heading"])
    # No fitted alignment. Only the declared heading and a translation at Spine are removed.
    protected = np.ones(63, bool)
    protected[0] = False
    if "finger_curve" in spec:
        i = spec["finger_curve"]["joint"]
        protected[i] = False
        for k in range(i + 1, 63):
            protected[k] = protected[p[k]]
    idx = np.flatnonzero(protected)
    e = norm((j[:, idx] - j[:, 1:2]) @ H - (s[:, idx] - s[:, 1:2])) * 1000
    angle = geodesic(g[:, idx], H @ old[:, idx])
    src = tr(old[:, p[1:]]) @ old[:, 1:]
    digits = np.r_[13:36, 40:63]
    if "finger_curve" in spec:
        digits = digits[digits != spec["finger_curve"]["joint"]]
    fingers = geodesic(m["local_rot"][:, digits], src[:, digits - 1])
    velocity = norm(np.diff(j[:, [70, 65, 71, 66]], axis=0)) / np.diff(d["t"])[:, None]
    stand = m["stance"][1:] & m["stance"][:-1]
    slip = velocity[np.tile(stand, (1, 2))]
    wrist = norm((j[:, [39, 12]] - j[:, 1:2]) @ H - (s[:, [39, 12]] - s[:, 1:2])) * 1000
    waist = geodesic(m["local_rot"][:, 1], src[:, 0])
    neutral = np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]])
    return {
        "pelvis_heading_gap_deg": float(geodesic(g[:, 0], H @ neutral).max()),
        "upper_max_mm": float(e.max()),
        "wrist_mean_mm": float(wrist.mean()),
        "rotation_max_deg": float(angle.max()),
        "fingers_max_deg": float(fingers.max()),
        "stance_slip_mm_s": float(slip.max() * 1000) if len(slip) else None,
        "forward_m": float(((j[-1, 0] - j[0, 0]) @ H)[2]),
        "waist_change_deg": float(waist.max()),
        "foot_min_mm": float(j[:, [67, 72], 1].min() * 1000),
        "stance_frames": int(stand.sum()),
        "pelvis_step_deg": float(geodesic(g[1:, 0], g[:-1, 0]).max()),
        "leg_step_deg": float(
            geodesic(m["local_rot"][1:, 63:], m["local_rot"][:-1, 63:]).max()
        ),
        "finger_motion_deg": float(
            geodesic(src[:, digits - 1], src[0, digits - 1]).max()
        ),
        "foot_target_mm": float(norm(j[:, [70, 65]] - m["anchors"]).max() * 1000),
    }


def compatible(metrics):
    # A preview veto, not an anatomical joint-limit model.
    return (
        metrics["leg_step_deg"] <= 40
        and metrics["pelvis_heading_gap_deg"] <= 80
        and metrics["foot_target_mm"] < 1
        and metrics["foot_min_mm"] >= 0
    )

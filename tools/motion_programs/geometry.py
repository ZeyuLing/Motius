import numpy as np

from scene import P


def hits(p, m):
    j = m["xyz"]
    result = np.zeros((len(j), 21), bool)
    for name, o in p["objects"].items():
        transform = m[name]
        x = (j - transform[:, None, :, 3]) @ transform[:, :, :3]
        if o["type"] == "hinge":
            l = (o["radius"] + 0.08) / 2
            x = x + [l, o["pivot"][1] - 1, -o.get("leaf_z", 0.045)]
            half = np.array([l, 1, 0.018])
        else:
            half = np.array(o["size"]) / 2
        a = x[:, P[1:22]]
        b = x[:, 1:22]
        d = b - a
        # Open interior slab test. Boundary contact counts as separation.
        half = half - 1.0e-6
        mask = abs(d) < 1.0e-12
        t0 = (-half - a) / np.where(mask, 1, d)
        t1 = (half - a) / np.where(mask, 1, d)
        enter = np.where(mask, -np.inf, np.minimum(t0, t1)).max(-1)
        exit = np.where(mask, np.inf, np.maximum(t0, t1)).min(-1)
        result |= (np.maximum(enter, 0) < np.minimum(exit, 1)) & ~np.any(
            mask & (abs(a) >= half), axis=-1
        )
    return result

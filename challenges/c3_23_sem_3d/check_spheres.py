"""Does the focus agree that the balls are full spheres on the carbon? The height map of S2-a/b assumes it. Here the height of every large
ball is measured a second time from focus alone (kit's stack, no sphere assumed) and compared with 2 r from its outline.

    python check_spheres.py 101 102 103 104"""
import sys

import numpy as np
from balls import find_balls, register, spheres_height
from fibres import evidence
from kit import OUT


def focus_height(e, z, mask, width):
    c = e[:, mask].mean(1)
    hs = np.arange(z.min(), z.max(), 0.02)
    G = np.exp(-0.5 * ((hs[:, None] - z[None]) / width) ** 2)
    G -= G.mean(1, keepdims=True)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    return hs[np.argmax(G @ c)]


rows = []
for task, width in (("S2-a", 2.0), ("S2-b", 1.2)):
    for seed in sys.argv[1:]:
        d = np.load(OUT / f"{task}_{seed}.npz")
        k = np.load(OUT / f"kit_{task}_{seed}.npz")
        px = float(d["pixel_um"])
        B = find_balls(register(d["stack"], len(d["stack"]) - 1), (d["wd_ground_m"] - d["wd_m"]) * 1e6, px, d["wide"])
        h = spheres_height(B, d["stack"].shape[1:], px)
        e, z = evidence(k["stack"], (k["wd_ground_m"] - k["wd_m"]) * 1e6, 1.0)
        g = focus_height(e, z, h < 0.1, width)                   # carbon and the smallest balls
        if g < z.min() + 0.3:
            print(task, seed, "left out: the carbon lies below the range of the kit's stack")
            continue
        yy, xx = np.mgrid[:h.shape[0], :h.shape[1]]
        for x, y, r in B[B[:, 2] * px > 0.7]:
            m = np.hypot(xx - x, yy - y) < 0.6 * r
            if m.sum() > 5000:
                rows.append((h[m].mean(), focus_height(e, z, m, width) - g))
                print(task, seed, "radius %.2f um: height at the cap from the outline %.2f um, from focus alone %.2f um" % (r * px, *rows[-1]), flush=True)
a = np.array(rows)
s, c = np.polyfit(a[:, 0], a[:, 1], 1)
print("%d balls: focus = %.3f x outline %+.2f um, scatter %.2f um (slope 1 = full spheres on the carbon; the constant is the focus bias on the carbon)"
      % (len(a), s, c, np.std(a[:, 1] - s * a[:, 0] - c)))
rng = np.random.default_rng(0)
b = [np.polyfit(*a[rng.integers(0, len(a), len(a))].T, 1)[0] for _ in range(4000)]
print("slope, 95 %% interval (balls drawn again at random): %.2f to %.2f" % tuple(np.percentile(b, (2.5, 97.5))))

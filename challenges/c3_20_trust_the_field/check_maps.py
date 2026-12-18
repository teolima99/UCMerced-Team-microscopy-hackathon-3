"""Are the per-pixel error bars of the phase map and of the gradient map right? python check_maps.py [FIRST_SEED] (validation scenes)
Prints the rms of (error / predicted error bar) over the map without its 8-pixel border: 1 is right, above 1 is overconfident."""
import sys
import numpy as np
from scenes import simulate
from trust import Geometry, analyse

g, I = Geometry(), (slice(8, -8), slice(8, -8))
first = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
print("counts contrast pairs  phase  gradient")
for c, v in ((5, 0.35), (15, 0.35), (50, 0.35), (100, 0.5)):
    for n in (4, 16):
        a, b = [], []
        for s in range(20):
            o, r, t = simulate(first + s, counts=c, visibility=v, pairs=n)
            q = analyse(np.array([g.spectrum(x) for x in o]), np.array([g.spectrum(x) for x in r]), g)
            e = q["phase"] - t; e -= e.mean()
            gy, gx = np.gradient(e)
            a.append(np.mean((e / q["sigma"])[I] ** 2)); b.append(np.mean(((gx ** 2 + gy ** 2) / q["sigma_grad"] ** 2)[I]))
        print(f"{c:6d} {v:8.2f} {n:5d} {np.sqrt(np.mean(a)):6.3f} {np.sqrt(np.mean(b)):9.3f}", flush=True)

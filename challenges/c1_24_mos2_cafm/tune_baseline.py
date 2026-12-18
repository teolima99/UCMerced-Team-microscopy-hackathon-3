"""Choose the threshold of the simple method on data set 1 (artificial defects, see evaluate.py). python tune_baseline.py DATA_DIR
With a second argument 2 it shows what the best threshold would have given on the test series itself (seeds 0 to 19)."""
import sys
import numpy as np
import baseline
from analyse import load
from evaluate import closed, path, real_profile, STRENGTH
from tracker import usable

D = int(sys.argv[2]) if len(sys.argv) > 2 else 1
s, V, px, zero, _ = load(sys.argv[1], D)
mask = closed(D, s["i_t"].shape, px)
prof = real_profile(3 - D)
y, x = np.mgrid[0:256, 0:256] * px + px / 2
ks = (3, 4, 5, 6, 8, 10, 13)
got = {k: [] for k in ks}
for seed in (range(100, 112) if D == 1 else range(20)):
    for st in STRENGTH:
        rng = np.random.default_rng(1000 * D + seed)
        p, size = path(rng, V, mask, px), rng.uniform(.8, 2.5)
        spot = np.exp(-((y - p[:, 0, None, None]) ** 2 + (x - p[:, 1, None, None]) ** 2) / 2 / size ** 2).astype(np.float32)
        c = st * np.array([prof[v] for v in V])
        z = baseline.zmaps(*[zero + (s[k] - zero) * (1 + c[:, None, None] * spot) for k in ("i_t", "i_r")], px, mask | ~usable(mask.shape[1:], px))
        for k in ks:
            got[k].append((np.hypot(*(baseline.track(z, px, k)[0] - p).T) < 2).mean())
for k in ks:
    print(k, "share of scans with the correct position, by strength:", np.round(np.reshape(got[k], (-1, len(STRENGTH))).mean(0), 3), "mean", round(np.mean(got[k]), 3))

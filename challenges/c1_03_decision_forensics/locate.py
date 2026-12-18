"""Find the image position (col x, row y of the patch centre, in img = norm(channel2).T) of every candidate patch."""
import numpy as np, pickle, sys
from loader import load_all
from numpy.lib.stride_tricks import sliding_window_view
D = sys.argv[1]
d = np.load(D + "/image.npy")
img = d[2].T; img = (img - img.min()) / (img.max() - img.min())
img = img.astype(np.float32)
W = sliding_window_view(img, (20, 20))  # [r0, c0, 20, 20]
idx = {}
for r0 in range(W.shape[0]):
    for c0 in range(W.shape[1]):
        idx[np.ascontiguousarray(W[r0, c0]).tobytes()] = (c0 + 10, r0 + 10)
T = load_all(D + "/raw")
out = {}; miss = 0; tot = 0
for k, t in T.items():
    P = np.full((len(t), 20, 2), -1, int)
    for i in range(len(t)):
        for j, p in enumerate(t[i]["patches"]):
            tot += 1
            q = idx.get(np.ascontiguousarray(p, dtype=np.float32).tobytes())
            if q is None: miss += 1
            else: P[i, j] = q
    out[k] = P
print("missing", miss, "of", tot)
np.savez(D + "/cand_pos.npz", **out)

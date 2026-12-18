"""Where the error of the gap comes from: shift of each of the five layers, across the layers, from the saved test predictions (nothing is fitted again).
Run in this folder: python figure_layers.py test three crystal atomap_start varied learned -> layers.png
Sign: + means away from layer 1 towards layer 5 of the same packet. A packet is Se-In-Se-In-Se."""
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT, PX, labels
from evaluate import axes

part, how = sys.argv[1], sys.argv[2:]; N = dict(three="ours, free columns", crystal="ours, tied to the crystal", atomap_start="Atomap from our start", atomap="Atomap alone", varied="network, varied crystals", learned="network, one crystal"); S = {}; rng = np.random.default_rng(0)
for h in how:
    A = []
    for r in json.load(open(ROOT / f"outputs/1.20/{h}_{part}.json")):
        L = labels(r["i"]); u, v = axes(L); P = L[:, :2] * PX; l = L[:, 4].astype(int); D = P[None] - P[:, None]; d = np.linalg.norm(D, axis=2)
        s = np.sign(np.median((D @ v)[(l[:, None] == 1) & (l[None] == 2) & (d < 290)])); E = {k: [] for k in range(1, 6)}
        for q in r["rows"]:
            if q[5] < 12: continue                                       # same border as in distances.py
            p = np.array(r["p"][int(q[7])]) - (q[3] * u + q[4] * v) / PX; E[int(l[np.argmin(((L[:, :2] - p) ** 2).sum(1))])].append(s * q[4])
        A.append([np.mean(E[k]) if E[k] else np.nan for k in range(1, 6)])
    A = np.array(A); b = rng.integers(0, len(A), (4000, len(A))); m = np.nanmean(A, 0); ci = np.percentile(np.nanmean(A[b], 1), [2.5, 97.5], axis=0); S[h] = m, ci
    print(h, "mean shift of layers 1-5, pm:", " ".join(f"{x:+.2f} [{lo:+.2f},{hi:+.2f}]" for x, lo, hi in zip(m, *ci)), "| gap = layer 1 - layer 5: %+.2f" % (m[0] - m[4]))
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8"}); fig, ax = plt.subplots(figsize=(8, 4.4), dpi=130)
for j, (h, c, k) in enumerate(zip(how, ("#257de0", "#00b894", "#f47230", "#7b4fc9", "#8a8a8a"), "o^sDv")):
    m, ci = S[h]; x = np.arange(5) + (j - (len(how) - 1) / 2) * .15; ax.errorbar(x, m, yerr=[m - ci[0], ci[1] - m], fmt=k, color=c, ms=8, mec="white", capsize=3, label=N[h])
ax.axhline(0, color="#9c9c9c", lw=1); ax.set_xticks(range(5), ["layer 1\nouter Se", "layer 2\nIn", "layer 3\nmiddle Se", "layer 4\nIn", "layer 5\nouter Se"]); ax.set_ylabel("mean shift across the layers, pm\n(+ : towards layer 5)"); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.22), ncol=3)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(pathlib.Path(__file__).parent / "layers.png")

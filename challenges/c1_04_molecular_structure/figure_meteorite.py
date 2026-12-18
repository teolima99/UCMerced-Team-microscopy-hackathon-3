"""meteorite.png: every meteorite series next to the simulated core that the method likes best, and the outline test. Needs results_meteorite.json and sims/."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

import match

R = json.load(open("results_meteorite.json")); M = R["molecules"]; I = {i["name"]: i for i in json.load(open("meteorite_series.json")) if i["run"]}
D = np.load("sims/meteorite.npz"); S = json.load(open("results_outline.json"))
CLEAR = {"00": 31.9, "01": 36.3, "02": 35.5, "02b": 38.3, "03": 38.9, "04": 41.3, "05": 19.4, "06": 19.8, "07": 23.5, "09-a": 22.5, "09-b": 22.8, "10": 15.2, "11-a": 12.4,
         "11-b": 12.3, "11-c": 11.2}                                     # set-point of the clearest image, picked by eye for this picture only
fig = plt.figure(figsize=(14, 8.4)); gs = fig.add_gridspec(3, 2, width_ratios=[2.5, 1], wspace=.2, hspace=.2)
left = gs[:, 0].subgridspec(5, 3, wspace=.08, hspace=.34)
for k, m in enumerate(M[2:]):
    cell = left[k // 3, k % 3].subgridspec(1, 3, wspace=.03); a = D[m["name"]]; w = m["window"]; z = I[m["name"]]["z"]; p = m["pose"]
    sim = match._rot(np.load(f"sims/cand_{m['best_core']}.npz")["H"], p["angle"], p["mirror"])[p["closest"]]
    f = np.conj(np.fft.rfft2(match._z(sim))); cc = np.fft.irfft2(np.fft.rfft2(match._z(a[w[0]])) * f, s=sim.shape); sim = np.roll(sim, np.unravel_index(cc.argmax(), cc.shape), (0, 1))
    sharp = int(np.argmin(np.abs(np.array(z) - CLEAR[m['name']])))
    for j, (im, t) in enumerate(((a[sharp], f"z {z[sharp]:.1f}"), (a[w[0]], f"z {z[w[0]]:.1f}"), (sim, m["best_core"]))):
        ax = fig.add_subplot(cell[0, j]); ax.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99)); ax.axis("off"); ax.set_title(t, fontsize=7.5, pad=2)
        if j == 0: ax.text(0, -.1, f"{m['name']}  rings {m['score']:.2f}, outline {m['outline_only']:.2f}" + ("" if m["refused"] else "  NAMED"), transform=ax.transAxes, fontsize=8.5, va="top", color="k" if m["refused"] else "#b3261e")
ax = fig.add_subplot(gs[0:2, 1])
ax.scatter([s["outline"] for s in S], [s["score"] for s in S], s=26, color="#d9822b", label="simulated, true core (24)")
ax.scatter([m["outline_only"] for m in M[2:]], [m["score"] for m in M[2:]], s=34, color="#1f5fa8", label="meteorite series (15)")
ax.scatter([m["outline_only"] for m in M[:2]], [m["score"] for m in M[:2]], s=46, marker="s", color="k", label="controls: PTCDA, TOAT")
ax.plot([.4, 1], [.4, 1], "k:", lw=1); ax.axhline(R["limit_core"], color="#b3261e", lw=1); ax.text(.41, R["limit_core"] + .007, "refusal limit (from simulation)", fontsize=8, color="#b3261e")
ax.set_xlim(.4, 1); ax.set_ylim(.4, 1); ax.set_xlabel("agreement of its blurred outline alone"); ax.set_ylabel("agreement of the best core, with its rings"); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_title("Above the dotted line, the rings add something", fontsize=10); ax.spines[["top", "right"]].set_visible(False)
fig.text(.13, .925, "Each molecule: a clear image | first image of the best-matching run | best simulated core (24 x 24 Angstrom)", fontsize=10)
fig.savefig("meteorite.png", dpi=100, bbox_inches="tight")

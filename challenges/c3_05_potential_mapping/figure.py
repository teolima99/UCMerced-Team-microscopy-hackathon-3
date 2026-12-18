"""Main figure: policies against space filling at equal time (test surfaces), and the closest plane of CoPc."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from surfaces import HERE
from analyse import OUT, load, ratio, table

rows = load("test")
names = ["random", "hybrid", "adaptive", "noncurrent", "ordered", "planned", "focused chosen"]
labels = ["random", "hybrid", "adaptive", "adaptive, no current", "space filling, by height", "adaptive plan, by height", "focused (near plane)"]
metrics = [("contrast_total", "Lateral contrast of the energy", "#0072B2", "o"), ("apex", "Apex energy", "#D55E00", "s"),
           ("df", "Frequency shift", "#555555", "^")]
fig = plt.figure(figsize=(13, 7.6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1])
axs = top.subplots(1, 2, sharey=True, sharex=True)
for ax, T in zip(axs, (8.2, 16.5)):
    for k, (m, lab, col, mk) in enumerate(metrics):
        t = table(rows, m, T)
        for i, q in enumerate(names):
            g, lo, hi, _ = ratio(t[q], t["spacefill"])
            y = -i + .22 * (1 - k)
            ax.plot([lo, hi], [y, y], color=col, lw=1.8)
            ax.plot(g, y, mk, color=col, ms=6, label=lab if i == 0 else None)
    ax.axvline(1, color="black", lw=.8)
    ax.set_xscale("log")
    ax.set_xticks([.5, .7, 1, 1.4, 2], ["0.5", "0.7", "1", "1.4", "2"])
    ax.minorticks_off()
    ax.set_yticks(range(0, -len(names), -1), labels)
    ax.set_title(f"{T} s of measurement", fontsize=10)
    ax.set_xlabel("Error relative to space filling (left is better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.25)
axs[0].legend(frameon=False, fontsize=8, loc="best")
top.suptitle("40 unseen synthetic surfaces, equal time: mean ratio and 95 % interval over surfaces", fontsize=11)

runs = [("spacefill", "Space filling"), ("adaptive", "Adaptive"), ("focused_chosen", "Focused")]
axs = bottom.subplots(1, 4)
d = [np.load(OUT / f"copc_{q}_16.5_c6.npz") for q, _ in runs]
ims = [d[0]["truth"][:, :, 0]] + [q["pred"][:, :, 0] for q in d]
lo, hi = ims[0].min(), ims[0].max()
for ax, im, name in zip(axs, ims, ["Measured map"] + [n for _, n in runs]):
    h = ax.imshow(im, origin="lower", extent=(d[0]["x"][0], d[0]["x"][-1], d[0]["y"][0], d[0]["y"][-1]), vmin=lo, vmax=hi, cmap="viridis")
    e = np.sqrt(np.mean((im - ims[0]) ** 2))
    ax.set_title(name + (f": error {e:.2f} Hz" if e else ""), fontsize=10)
    ax.set_xlabel("x (Å)")
axs[0].set_ylabel("y (Å)")
bottom.colorbar(h, ax=axs, label="Frequency shift (Hz)", shrink=.85)
bottom.suptitle("CoPc on Au(111), closest plane (z = 0.15 Å), 16.5 s, one orientation of the map", fontsize=11)
fig.savefig(HERE / "c305.png", dpi=150)

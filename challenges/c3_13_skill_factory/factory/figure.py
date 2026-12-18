"""Figure of the README from saved results: simulator images with the particles the skills found, and every start with its calls and cost.
python figure.py"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

H = Path(__file__).resolve().parent
F = np.load(H / "results/figure_frames.npz")
INK, GREY, PASS, FAIL, APART = "#191919", "#666666", "#2a78d6", "#d03b3b", "#b5b5b5"
MARK = {"found": ("#39e639", "o"), "missed": ("#ff5050", "s"), "false": ("#ffb000", "X")}

fig = plt.figure(figsize=(15, 10.6))
big = fig.add_axes([0.01, 0.392, 0.535, 0.545])
small = [fig.add_axes([0.01, 0.0, 0.262, 0.345]), fig.add_axes([0.283, 0.0, 0.262, 0.345])]
TEXT = [(big, "start3", "start3", "A  Asked: round particles, 40-120 nm. Start 3, passed: %d of %d found, %d false, F1 %.2f"),
        (small[0], "start3", "start1", "B  First start, failed. Same case:\n%d of %d found, %d false, F1 %.2f"),
        (small[1], "lacey", "lacey", "C  Skill of A on lacey carbon (20-60 nm): fails\n%d of %d found, %d false, F1 %.2f")]
for ax, image, name, text in TEXT:
    im = F[image + "_image"]
    n = im.shape[0]
    wide = ax is big
    top, bottom = (n * 0.14, n * 0.86) if wide else (0, n)                       # the large panel shows a slightly lower strip
    ax.imshow(im, cmap="gray", vmin=0, vmax=25, interpolation="antialiased")
    for k, (col, mk) in MARK.items():
        q = F[name + "_" + k]
        if len(q):
            ax.scatter(q[:, 1], q[:, 0], s=150 if wide else 60, marker=mk if k != "false" else "x", lw=1.6 if wide else 1.1, clip_on=True,
                       **({"color": col} if k == "false" else {"facecolors": "none", "edgecolors": col}))
    ax.set(xlim=(0, n), ylim=(bottom, top), xticks=[], yticks=[])
    ax.set_title(text % (F[name + "_n_found"], F[name + "_n_found"] + F[name + "_n_missed"], F[name + "_n_false"], F[name + "_f1"]), fontsize=11.5, loc="left", color=INK)
    bar = 500 / float(F["px_nm"])
    ax.plot([n * 0.04, n * 0.04 + bar], [bottom - n * 0.04] * 2, color="white", lw=4)
    ax.text(n * 0.04 + bar / 2, bottom - n * 0.055, "500 nm", color="white", ha="center", va="bottom", fontsize=10)

starts = list(csv.DictReader(open(H / "log/starts.csv")))
NAMES = {"tem_autofocus": "Focus", "eucentric_height": "Specimen height", "center_c2_aperture": "Centre the aperture", "find_particles": "Find particles", "raster_count": "Count particles"}
ax = fig.add_axes([0.665, 0.065, 0.325, 0.865])
y = 0
for t, title in NAMES.items():
    ax.text(0.052, y, title, fontsize=11, fontweight="bold", color=INK, va="center")
    y += 1
    for s in (s for s in starts if s["task"] == t):
        usd, out = float(s["usd"]), s["outcome"]
        apart = "not counted" in s["counted_in"]
        col = APART if apart else PASS if out == "passed" else FAIL
        ax.barh(y, usd - 0.05 if usd > 0.05 else 0, left=0.05, height=0.62, color=col)
        label = "passed" if out == "passed" else "FAILED" if out == "failed" else "aborted"
        ax.text(max(usd, 0.05) * 1.1, y, "%s call%s, \\$%.2f, %s%s" % (s["calls"], "" if s["calls"] == "1" else "s", usd, label, ", not counted" if apart else ""), va="center", fontsize=9.3,
                color=INK, fontweight="bold" if out == "failed" else "normal")
        ax.text(0.047, y, ("first start" if s["start"] == "1" else "start " + s["start"]) + (" *" if s["simulator"] == "old" else ""), ha="right", va="center", fontsize=9.3, color=INK)
        y += 1
    y += 0.35
ax.set(xscale="log", xlim=(0.05, 130), ylim=(y - 0.3, -0.7), yticks=[], xticks=[0.1, 1, 10])
ax.set_xticklabels(["\\$0.10", "\\$1", "\\$10"])
ax.tick_params(colors=GREY, labelsize=9.5)
ax.minorticks_off()
for k in ("top", "right", "left"):
    ax.spines[k].set_visible(False)
ax.spines["bottom"].set_color(APART)
ax.set_title("D  All 28 starts of the factory: model calls and cost", fontsize=11.5, loc="left", color=INK, x=-0.36)
ax.set_xlabel("cost of the model calls, US dollars (log scale)     * older simulator version", fontsize=9.5, color=GREY, x=0.36)
fig.legend(handles=[Line2D([], [], ls="", marker="o", mfc="none", mec="#1a9e1a", mew=1.8, ms=9, label="asked and found"),
                    Line2D([], [], ls="", marker="s", mfc="none", mec="#e03030", mew=1.8, ms=9, label="asked, missed"),
                    Line2D([], [], ls="", marker="x", color="#d08a00", mew=1.8, ms=9, label="false (not asked or not there)")],
           loc="upper left", bbox_to_anchor=(0.005, 1.003), ncol=3, frameon=False, fontsize=10.5)
fig.savefig(H.parent / "factory.png", dpi=110)

"""Figure from the side-by-side scoring (log/pair_*_701_30.jsonl): cases passed and mean run time per task; quality of the particle
search, case by case; counted against true number of particles.   python figure.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from compare_pair import TASKS, load

HERE = Path(__file__).resolve().parent
SIDES = [("these skills", "#257de0", "o", load("skills", 701, 30)), ("references", "#f47230", "D", load("reference", 701, 30))]
REFNAME = {"tem_autofocus": "maker's autofocus", "eucentric_height": "maker's autofocus, stage", "center_c2_aperture": "usual alignment",
           "find_particles": "textbook segmentation", "raster_count": "one defocused frame"}
INK, GREY = "#191919", "#666666"

fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1.35, 1, 1]})
for i, t in enumerate(TASKS):
    y = len(TASKS) - 1 - i
    for k, (_, col, _, data) in enumerate(SIDES):
        ok, sec = np.array([r["ok"] for r in data[t]]), np.mean([r["seconds"] for r in data[t]])
        ax.barh(y + 0.17 - 0.34 * k, ok.mean(), height=0.3, color=col)
        ax.text(ok.mean() + 0.02, y + 0.17 - 0.34 * k, "%d / %d   %.0f s" % (ok.sum(), len(ok), sec), va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(TASKS)))
ax.set_yticklabels(["%s\n(reference: %s)" % (t, REFNAME[t]) for t in TASKS][::-1], fontsize=8.5, color=INK)
ax.set(xlim=(0, 1.3), xticks=[0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("share of cases passed (passed / cases, mean run time)", color=INK)
ax.set_title("Five procedures, 30 new cases each", fontsize=11, color=INK, loc="left")
ax.tick_params(axis="y", length=0)

groups = [(lo, a) for a in (1.0, 3.0) for lo in (10.0, 20.0, 40.0)]
for k, (_, col, mk, data) in enumerate(SIDES):
    for r in data["find_particles"]:
        g = groups.index((r["params"]["size_nm"][0], r["params"]["aspect"][0]))
        bx.scatter(g - 0.15 + 0.3 * k, r["f1"], s=26, color=col, marker=mk, lw=0, alpha=0.8)
bx.axhline(0.6, color=INK, lw=1.4, ls=(0, (3, 2)))
bx.text(5.45, 0.605, "limit", ha="right", va="bottom", fontsize=8.5, color=INK)
bx.set_xticks(range(6))
bx.set_xticklabels(["%d-%d\n%s" % (lo, 3 * lo, "round" if a < 2 else "needle") for lo, a in groups], fontsize=8.5)
bx.set(ylim=(0, 1), xlim=(-0.5, 5.5))
bx.set_xlabel("particles asked for (size in nm, shape)", color=INK)
bx.set_ylabel("F1 (1 = all found, none false)", color=INK)
bx.set_title("find_particles, each case", fontsize=11, color=INK, loc="left")

for _, col, mk, data in SIDES:
    cx.scatter([r["true"] for r in data["raster_count"]], [r["count"] for r in data["raster_count"]], s=26, color=col, marker=mk, lw=0, alpha=0.8)
lo, hi = min(cx.get_xlim()[0], cx.get_ylim()[0]), max(cx.get_xlim()[1], cx.get_ylim()[1])
cx.plot([lo, hi], [lo, hi], color=GREY, lw=1, zorder=0)
cx.axhline(227, color=INK, lw=1.4, ls=(0, (3, 2)), zorder=0)
cx.text(lo + 3, 228, "answer 227,\nwithout looking", ha="left", va="bottom", fontsize=8.5, color=INK)
cx.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
cx.set_xlabel("true number of particles in the region", color=INK)
cx.set_ylabel("counted", color=INK)
cx.set_title("raster_count, each case", fontsize=11, color=INK, loc="left")
for a in (ax, bx, cx):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.legend(handles=[Line2D([], [], color=c, marker=k, ls="", ms=7, label=n) for n, c, k, _ in SIDES], loc="lower center", ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(HERE / "heldout.png", dpi=150)

"""Figures from the saved test runs.
    python figure.py RUNS_FOLDER
RUNS_FOLDER/SPECIMEN_SEED/SPECIMEN holds what a run wrote; scores come from results/recentre_runs.csv.
result.png: the final image, whole frame, and below it the last diffraction pattern. For each specimen the run in the middle by
score among its nine (a run without an image has score 0), then the run with the lowest score among all that took an image.
lattice.png: the middle 14 nm of the same images, enlarged.
scores.png: the score of every run, after the first and after the second image."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import zone

NAMES = {"MgO_small_cubes": "MgO, small cubes", "MgO_cubes_on_lacey": "MgO on strands", "MgO_Au_ZnO_powder": "MgO in a powder",
         "Au_on_holey_carbon": "Au", "Ag_nanoprisms": "Ag prisms", "FeOx_core_shell": "Fe oxide", "needles_on_holey": "ZnO needles",
         "nanotubes_on_lacey": "nanotubes"}
FIRST, FINAL = "score_end_after_first_image", "score_centred_and_image_again"
rows = list(csv.DictReader(open("results/recentre_runs.csv")))

show = []
for s in NAMES:
    runs = sorted((r for r in rows if r["specimen"] == s), key=lambda r: float(r[FINAL]))
    if runs:
        show.append((NAMES[s], runs[len(runs) // 2]))
show.append(("POOR CASE: " + "MgO on strands", min((r for r in rows if float(r[FINAL]) > 0), key=lambda r: float(r[FINAL]))))
assert show[-1][1]["specimen"] == "MgO_cubes_on_lacey"

fig = plt.figure(figsize=(13, 14.2), constrained_layout=True)
axes = fig.subplots(4, 4, height_ratios=(1, 0.78, 1, 0.78))
for k, (name, r) in enumerate(show):
    a, b = axes[2 * (k // 4):2 * (k // 4) + 2, k % 4]
    run = Path(sys.argv[1]) / ("%s_%s" % (r["specimen"], r["seed"])) / r["specimen"]
    im = np.load(run / ("%s_hrtem_centred.npy" % r["specimen"]))        # the final image, nothing cut away
    lo, hi = np.percentile(im, [0.5, 99.5])
    n, colour = im.shape[0], "#c00000" if "POOR" in name else "black"
    a.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="antialiased")
    a.plot(n / 2, n / 2, "+", color="red", ms=20, mew=2.5)
    a.plot([40, 40 + 20 / 0.0874], [n - 50] * 2, color="yellow", lw=4)
    a.text(40, n - 75, "20 nm", color="yellow", fontsize=12, weight="bold")
    a.set_title("%s\nrun %s, score %.2f" % (name, r["seed"], float(r[FINAL])), fontsize=13, color=colour, weight="bold")
    a.set_xlabel("off centre: %.0f %% of the frame" % (100 * float(r["off_centre_second_image"])), fontsize=11.5, color=colour)
    files = sorted(run.glob("pattern_*.npy"))
    P, half = np.load(files[-1]), 270
    cx, cy = np.median([zone.pattern_geometry(np.load(f))[0] for f in files], axis=0)
    b.imshow(np.log10(np.clip(P, 10, None)), cmap="inferno")
    b.set(xlim=(cx - half, cx + half), ylim=(cy + 0.78 * half, cy - 0.78 * half))
    b.set_xlabel("axis [%s], %.1f mrad left" % (r["zone_axis"], float(r["angle_mrad"])), fontsize=11.5, color=colour)
    for q in (a, b):
        q.set(xticks=[], yticks=[])
    if k % 4 == 0:
        a.set_ylabel("final image, whole frame", fontsize=12)
        b.set_ylabel("last diffraction pattern", fontsize=12)
fig.savefig("result.png", dpi=85)

fig, axes = plt.subplots(2, 4, figsize=(13, 7.3), constrained_layout=True)
for a, (name, r) in zip(axes.flat, show):
    im = np.load(Path(sys.argv[1]) / ("%s_%s" % (r["specimen"], r["seed"])) / r["specimen"] / ("%s_hrtem_centred.npy" % r["specimen"]))
    c = im[512 - 80:512 + 80, 512 - 80:512 + 80]
    a.imshow(c, cmap="gray", vmin=np.percentile(c, 0.5), vmax=np.percentile(c, 99.5))
    a.plot([8, 8 + 2 / 0.0874], [150] * 2, color="yellow", lw=4)
    a.text(8, 145, "2 nm", color="yellow", fontsize=12, weight="bold")
    a.set(xticks=[], yticks=[])
    a.set_title("%s, run %s" % (name, r["seed"]), fontsize=12)
fig.savefig("lattice.png", dpi=70)

fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
for i, s in enumerate(NAMES):
    for key, dy, c, m in ((FIRST, 0.16, "#d95f02", "s"), (FINAL, -0.12, "#1b7837", "o")):
        v = [float(r[key]) for r in rows if r["specimen"] == s]
        if v:
            ax.plot(v, np.full(len(v), i + dy) + np.linspace(-0.07, 0.07, len(v)), m, color=c, ms=6, alpha=0.75, mew=0)
            ax.plot([np.mean(v)] * 2, [i + dy - 0.13, i + dy + 0.13], color=c, lw=2.5)
    if s == "nanotubes_on_lacey":
        ax.text(0.03, i, "not attempted (0)", va="center", color="0.45")
ax.set(yticks=range(len(NAMES)), yticklabels=list(NAMES.values()), xlim=(-0.03, 1), xlabel="score of a run (1 is the best); line: mean")
ax.set_ylim(len(NAMES) - 0.5, -0.6)
ax.grid(axis="x", color="0.9")
ax.set_axisbelow(True)
ax.plot([], [], "o", color="#1b7837", label="centred, image taken again (published)")
ax.plot([], [], "s", color="#d95f02", label="same runs, stopped after the first image")
ax.legend(frameon=False, loc="lower right", fontsize=9)
for e in ("top", "right"):
    ax.spines[e].set_visible(False)
fig.savefig("scores.png", dpi=90)

"""Summary figure from results/filling.txt (nothing is recomputed): python figure_summary.py -> summary.png"""
import re, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = pathlib.Path(__file__).parent; T = (H / "results/filling.txt").read_text().split("\n")
C = dict(linear="#9c9c9c", biharmonic="#f47230", unet="#257de0", prev="#00b894")
row = {}
for l in T:
    m = re.match(r"(random_rows|regular_rows|pixel_runs|lakes|cut) +(\d) +([\d.]+) +(.*)", l)
    if m and (m[1], int(m[2])) not in row: v = list(map(float, m[4].split())); row[m[1], int(m[2])] = (float(m[3]), v[0], v[4], v[8], v[12])
scan = {}
for l in T:
    m = re.match(r"(0\.\d+) (\w+) +(prev|noprev) +n= *\d+ +([\d.]+) +([\d.]+)", l)
    if m and (float(m[1]), m[2], m[3]) not in scan: scan[float(m[1]), m[2], m[3]] = float(m[4])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=130, gridspec_kw=dict(width_ratios=[1.9, 1]))
names = dict(random_rows="random lines", regular_rows="regular lines", pixel_runs="pixel runs", lakes="lakes (holes)", cut="bottom cut off"); x0, ticks, lab = 0, [], []
for p, n in names.items():
    L = sorted((row[p, k] for k in range(4)), key=lambda r: r[0]); x = x0 + np.arange(4)
    for j, (k, mk) in enumerate(zip(C, "sD o^".replace(" ", ""))): a.plot(x, [r[1 + j] for r in L], mk + "-", color=C[k], ms=6, lw=2, mec="white", mew=.8)
    ticks += list(x); lab += [f"{r[0]:.0f}" for r in L]; a.text(x0 + 1.5, 150, n, ha="center", color="#191919"); x0 += 5
a.set_yscale("log"); a.set_ylim(.2, 260); a.set_xticks(ticks, lab, fontsize=8); a.set_xlabel("missing pixels, % (inside each kind of damage)"); a.set_ylabel("mean squared error x 1000\n(missing pixels, image in 0-1)")
a.set_title("A  Filling one image, 16 frames of three unseen days: lower is better", loc="left", fontsize=11)
a.legend([plt.Line2D([], [], color=c, marker=m, lw=2) for c, m in zip(C.values(), "sDo^")], ["linear between lines", "biharmonic (classical fill)", "our network, one image", "our network + previous frame"], frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, .9))
S = [("regular lines, network + previous frame", "#00b894", "^", "regular", "prev"), ("regular lines, network alone", "#257de0", "o", "regular", "noprev"), ("lines chosen by uncertainty (+ previous frame)", "#6a4ce2", "*", "adaptive", "prev")]
for n, c, m, p, v in S: b.plot([25, 40, 50], [scan[f, p, v] for f in (.25, .4, .5)], m + "-", color=c, lw=2, ms=12 if m == "*" else 7, mec="white", mew=.8, label=n)
b.set_ylim(0, 1.2); b.set_xticks([25, 40, 50]); b.set_xlabel("lines measured, %"); b.set_ylabel("mean squared error x 1000 (unmeasured pixels)"); b.set_title("B  Lines chosen inside the frame, 7 frames", loc="left", fontsize=11); b.legend(frameon=False, fontsize=8.5, loc="upper right")
for q in (a, b): q.grid(axis="y", color="#e6e6e6", lw=.8); q.set_axisbelow(True); [q.spines[s].set_visible(False) for s in ("top", "right")]
fig.tight_layout(); fig.savefig(H / "summary.png")

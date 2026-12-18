"""Main figure: the columns lost after cleaning, and where a lower brightness limit fails. Run after `python limit.py experimental` and `python limit.py unused`.
Run in this folder: python figure_lost.py -> figure_lost.png (seconds)"""
import csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from limit import images, localization_metrics, scaled, ways

LOW = 1 / 16; GOLD, RED, GREEN, GREY = "#f2a600", "#ec4647", "#00b894", "#8c8c8c"
real = [(r, *ways(i), i) for _, i, r, _ in images("experimental")]
worst = int(np.argmax([localization_metrics(w["cleaned", .25], r)["fn"] for r, w, _, _ in real])); ref, W, clean, img = real[worst]
name, nimg, nref, _ = next(q for q in images("unused") if q[3] == "noise-11"); NW, nclean = ways(nimg)                    # first unused scene, noisiest level: not picked

plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c8c8c8"}); fig, ax = plt.subplots(2, 3, figsize=(15, 10.6), dpi=100)


def show(a, I, ref, xy, title):
    a.imshow(np.sqrt(np.clip(scaled(I), 0, 1)), cmap="gray")
    if xy is not None: a.scatter(*ref.T, s=105, fc="none", ec=GOLD, lw=1.4); a.scatter(*xy.T, s=15, color=RED)
    a.set_title(title, fontsize=12); a.set_xlim(-.5, 127.5); a.set_ylim(127.5, -.5); a.axis("off")


say = lambda xy, r: "{fn} missed, {fp} extra".format(**localization_metrics(xy, r))
show(ax[0, 0], img, ref, None, f"Real image {worst}, as recorded")
show(ax[0, 1], clean, ref, W["cleaned", .25], f"Cleaned, limit 25 %: {say(W['cleaned', .25], ref)}")
show(ax[0, 2], clean, ref, W["cleaned", LOW], f"Same cleaned image, limit 6 %: {say(W['cleaned', LOW], ref)}")

c = list(csv.DictReader(open("results/lost_columns.csv"))); x, y = (np.array([float(q[k]) for q in c]) for k in ("brightest_raw", "brightest_cleaned")); lost = np.array([q["cleaned_limit_025"] == "0" for q in c])
a = ax[1, 0]; a.axhline(.25, color="k", lw=1, ls="--"); a.axvline(.25, color="k", lw=1, ls="--"); a.plot([0, .8], [0, .8], color="#d0d0d0", lw=1, zorder=0)
a.scatter(x[~lost], y[~lost], s=16, color=GREEN, label="found after cleaning"); a.scatter(x[lost], y[lost], s=20, color=RED, label=f"lost after cleaning ({lost.sum()})")
a.set_xlim(0, .8); a.set_ylim(0, .8); a.text(.79, .258, "limit 25 %", ha="right", va="bottom", fontsize=10); a.set_xlabel("brightest pixel of the column in the raw image"); a.set_ylabel("the same, cleaned image"); a.legend(frameon=False, loc="lower right"); a.set_title("All lost columns are dimmer than the limit\n(faint columns of the 10 real images)", fontsize=12)

T = {(q["noise_level"], q["image"], q["limit"]): float(q["f1"]) for q in csv.DictReader(open("results/limit_unused.csv")) if q["area"] == "whole image"}; L = [f"noise-{k:02d}" for k in range(12)]
a = ax[1, 1]
for m, col in (("cleaned", GREEN), ("raw", GREY)):
    for t, ls, n in (("0.25", "-", "25 %"), ("0.0625", "--", "6 %")): a.plot(range(12), [T[l, m, t] for l in L], ls, color=col, lw=2.2, marker="o" if ls == "-" else "s", ms=5, label=f"{m}, limit {n}")
a.set_xlabel("noise level (0 = least noise)"); a.set_ylabel("F1 (1 = all found, none invented)"); a.set_ylim(0, 1.03); a.grid(axis="y", color="#e6e6e6"); a.legend(frameon=False, loc="lower left"); a.set_title("200 new synthetic scenes", fontsize=12)
show(ax[1, 2], nimg, nref, NW["raw", LOW], f"Failure: raw image with much noise, limit 6 %:\n{say(NW['raw', LOW], nref)}")
for a in ax[1, :2]: [a.spines[s].set_visible(False) for s in ("top", "right")]
fig.text(.5, .015, "Yellow rings: known columns. Red dots: columns found by the organisers' finder. Images drawn with the square root of the brightness, so that faint columns can be seen.", ha="center", fontsize=11)
fig.tight_layout(rect=(0, .035, 1, 1)); fig.savefig("figure_lost.png")
print("missed after cleaning, limit 25 % and 6 %, image by image:", [tuple(localization_metrics(w["cleaned", t], r)["fn"] for t in (.25, LOW)) for r, w, _, _ in real])
print("real image", worst, "| noisy example", name, {f"{k[0]} {k[1]}": say(v, nref) for k, v in NW.items()})

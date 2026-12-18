#!/usr/bin/env python3
"""Main figure from the files written by verify.py and support.py:  python figure.py results  ->  result.png next to this script."""
import csv, json, pathlib, sys
import numpy as np
import matplotlib
from scipy.ndimage import gaussian_filter
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results")
z, s = np.load(d / "maps.npz"), np.load(d / "smooth_map.npz")
res = json.load(open(d / "support.json"))
BLUE, ORANGE, GREEN = "#2a6fbb", "#d9772b", "#2f8f5b"
fig, ax = plt.subplots(2, 3, figsize=(15.5, 7.4), layout="constrained", gridspec_kw={"height_ratios": [1, 1.25]})
x, y = (np.arange(40) - 19.5) * .5, (np.arange(22) - 10.5) * .5
core = z["core"]
X, Y = np.meshgrid(x, y)
tx, ty, turn = s["registration"]                                           # optical pixel -> place on the AFM map
co, si = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
on_afm = lambda u, v: (co * u - si * v + tx, si * u + co * v + ty)
AX, AY = np.meshgrid((np.arange(128) + .5) * 20 / 128 - 10, (np.arange(64) + .5) * 10 / 64 - 5)
near = np.argmin((AX[..., None] - on_afm(X, Y)[0].ravel()) ** 2 + (AY[..., None] - on_afm(X, Y)[1].ravel()) ** 2, -1)
corners = np.transpose(on_afm(np.array([-8, 8, 8, -8, -8]), np.array([-3.5, -3.5, 3.5, 3.5, -3.5])))


def image(a, im, title, ext=(-10, 10, -5, 5), cmap="viridis", lim=(1520, 1890)):
    a.set_facecolor("#dddddd")
    a.set_title(title, fontsize=12)
    a.set(xlabel="x (µm)", ylabel="y (µm)", xlim=(-10, 10), ylim=(-5, 5))
    return a.imshow(im, origin="lower", extent=ext, cmap=cmap, vmin=lim[0], vmax=lim[1])


cut = lambda m: np.where(s["no_optical_pixel"] | (abs(AY) > 4.6), np.nan, m)
im = image(ax[0, 0], cut(z["pl"].ravel()[near]), "Measured PL moved onto the AFM map\n(white lines: ridges in the AFM height)")
ax[0, 0].contour(AX, AY, gaussian_filter(z["height_nm"], 3), levels=[12], colors="w", linewidths=1.3)
fig.colorbar(im, ax=ax[0, 0], label="PL (counts)", shrink=.62)
im = image(ax[0, 1], cut(s["smooth"]), "Our answer: smooth map\n(detail from 1.4 µm up; the optics reach 0.6)")
fig.colorbar(im, ax=ax[0, 1], label="PL (counts)", shrink=.62)

im = image(ax[0, 2], cut(s["smooth_half90"]), "Its uncertainty: ± counts, 90 % band\n(× = unseen pixel where the band failed)", cmap="Greys", lim=(0, 240))
fig.colorbar(im, ax=ax[0, 2], label="± PL (counts)", shrink=.62)
miss = core & (abs(z["pl"] - s["unseen"]) > s["unseen_half90"])
ax[0, 2].scatter(*on_afm(X[miss], Y[miss]), marker="x", s=26, c="#c0262d", lw=1.4)
ax[0, 2].plot(*corners.T, "k--", lw=.8)

im = image(ax[1, 0], cut(s["sharp"]), "What the data cannot decide: the same model\nwith sharp AFM. Do not read the texture")
fig.colorbar(im, ax=ax[1, 0], label="PL (counts)", shrink=.62)

a = ax[1, 1]
scan = list(csv.DictReader(open(d / "blur_scan.csv")))
for g, c, n in (("4 column strips (first version)", BLUE, "unseen strips"), ("8 blocks (2 x 4)", ORANGE, "unseen blocks")):
    a.plot(*zip(*[(float(r["blur_fwhm_um"]), float(r["rmse"])) for r in scan if r["folds"] == g and r["channels"] == "topography"]), "o-", ms=4, color=c, label=n)
r1 = res["R1 smooth against sharp, error in counts"]
a.plot([.6, .9, 1.2, 1.5, 1.8, 2.2, 2.6, 3, 4], [r1["topography"]] + [r1[f"topography@{w}"] for w in (.9, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 4.0)],
       "o-", ms=4, color=GREEN, label="border, not tested before")
a.axvline(1.5, color="k", lw=.8, ls=":")
a.text(1.54, 78, "our map", fontsize=10)
a.text(.52, 65.5, "sharp map", fontsize=10)
a.set(xlabel="Total blur, AFM smoothing + optics (µm)", xlim=(.45, 4.1), ylabel="Error on unseen pixels (counts)", ylim=(44, 84))
a.set_title("Removing fine AFM detail lowers the error", fontsize=12)
a.legend(fontsize=10, loc="lower right")

a, r = ax[1, 2], 5                                                          # second row of the test area from below
p, h = s["unseen"][r, 4:36], s["unseen_half90"][r, 4:36]
a.fill_between(x[4:36], p - h, p + h, color=BLUE, alpha=.2, lw=0, label="90 % band")
a.plot(x[4:36], p, color=BLUE, lw=2, label="prediction, strip left out")
a.plot(x[4:36], z["pl"][r, 4:36], "k.-", lw=.8, ms=6, label="measured")
a.set(xlabel="x in the PL image (µm)", ylabel="PL (counts)", xlim=(-8, 8), ylim=(1400, 2150))
a.set_title(f"One line of unseen pixels (y = {y[r]:.2f} µm)\nleft: flat, dark film that we predict too bright", fontsize=12)
a.legend(fontsize=9, loc="upper left", ncol=2, columnspacing=1)
fig.savefig(pathlib.Path(__file__).parent / "result.png", dpi=125)
part = [miss[4:18, 4 + 8 * i:12 + 8 * i].mean() for i in range(4)]
print("outside the band:", miss.sum(), "of", core.sum(), "by strip", np.round(part, 3))
print("misses per row", miss[4:18, 4:12].sum(1), "by sign", ((s['unseen'] > z['pl']) & miss).sum())

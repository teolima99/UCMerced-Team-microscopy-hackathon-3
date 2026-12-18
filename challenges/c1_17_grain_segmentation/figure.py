"""grains.png: the three films with their outlines, the failure, the size distributions, the enlargement test.
channels.png: the dielectric images, which channels help, the labelled real images. python figure.py OUT_FOLDER"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import FILMS, load_all
from metrics import NM, diameters, relief, without_hollows

BLUE, ORANGE, GREY, RED = "#2a78d6", "#ff8c1a", "#8a8a86", "#d62728"
FILM = ("#2a78d6", "#d9661f", "#2e8b57")
out = sys.argv[1]
sim, hol = json.load(open(f"{out}/simulated.json")), json.load(open(f"{out}/hollows.json"))
z = np.load(f"{out}/real_grains.npz")
water, net = z["baseline"], z["height"]
data = load_all()
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 16})
c = slice(64, 192)                                           # the centre of field 3 of each film: not chosen by its look


def show(a, im, lab, title, red=()):
    side = len(im) * NM
    a.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.5), extent=(0, side, side, 0))
    if lab is not None:
        t = np.arange(len(im)) * NM + NM / 2
        for k in np.unique(lab):
            if k in red:
                a.contourf(t, t, (lab == k).astype(float), [0.5, 2], colors=[RED], alpha=0.4)
            a.contour(t, t, lab == k, [0.5], colors=ORANGE, linewidths=1.4)
    a.set_title(title)
    a.set_xticks([0, 100, 200]); a.set_yticks([0, 100, 200])


fig = plt.figure(figsize=(19, 20))
gs = fig.add_gridspec(3, 12, height_ratios=[1, 1, 0.85], hspace=0.2, wspace=1.6)
for j, f in enumerate(FILMS):
    im = data[f, 3]["height"][c, c]
    show(fig.add_subplot(gs[0, 4 * j:4 * j + 4]), im, None, f"{f}: measured height")
    a = fig.add_subplot(gs[1, 4 * j:4 * j + 4])
    show(a, im, water[3 * j + 2][c, c], f"{f}: our outlines (watershed)")
    a.set_xlabel("nm")
r = relief(data["HfO2", 3]["height"], net[2])
a = fig.add_subplot(gs[2, 0:4])
show(a, data["HfO2", 3]["height"][c, c], net[2][c, c], "Failure: network, hollows in red\n(HfO2, same area)", {i for i, v in r.items() if v < 0})
a.set_xlabel("nm")
for col, lab, get, t in ((4, water, lambda h, x: diameters(x), "Watershed"), (7, net, without_hollows, "Network, no hollows")):
    a = fig.add_subplot(gs[2, col:col + 3])
    for i, f in enumerate(FILMS):
        got = [get(data[f, p + 1]["height"], lab[3 * i + p]) for p in range(3)]
        x = np.arange(5, 71)
        a.plot(x, 100 * np.mean([[w[d <= v].sum() / w.sum() for v in x] for d, w in got], 0), color=FILM[i], lw=2.5, label=f)
    a.set_xlabel("grain diameter (nm)")
    a.set_ylabel("grains smaller than this (%)")
    a.set_title(f"Grain sizes\n{t}")
    a.legend(frameon=False, fontsize=13, loc="lower right")
a = fig.add_subplot(gs[2, 10:12])
a.plot([0, 20], [0, 20], "k--", lw=1.2, label="ideal")
for n, col, t in (("watershed", GREY, "watershed"), ("network, no hollows", BLUE, "network")):
    v = hol["zoom"][n]
    a.errorbar([0, 10, 20], [0] + v["growth"], [0] + v["se"], color=col, marker="o", lw=2.5, label=t)
a.set_xlabel("image enlarged by (%)")
a.set_ylabel("measured size grows by (%)")
a.set_title("Can it see a\nsize change?")
a.set_ylim(-1, 37)
a.legend(frameon=False, fontsize=13, loc="upper left")
fig.savefig("grains.png", dpi=62, bbox_inches="tight")

fig = plt.figure(figsize=(19, 14))
gs = fig.add_gridspec(2, 12, height_ratios=[1, 0.95], hspace=0.35, wspace=1.3)
for j, f in enumerate(FILMS):
    a = fig.add_subplot(gs[0, 4 * j:4 * j + 4])
    show(a, data[f, 3]["amplitude"][c, c], water[3 * j + 2][c, c], f"{f}: SDM amplitude,\noutlines from the height")
    a.set_xlabel("nm")
names = ["baseline", "height", "error", "amplitude", "phase", "amplitude+phase", "height+error", "height+amplitude+phase", "all four"]
label = ["height, watershed", "network: height", "error signal", "amplitude", "phase", "amplitude + phase", "height + error", "height + amplitude + phase", "all four"]
a = fig.add_subplot(gs[1, 3:7])
y = np.arange(len(names))[::-1]
a.barh(y + 0.19, [sim["testA"][n]["grain_f1"] for n in names], 0.36, color=BLUE, label="same kind of simulation")
a.barh(y - 0.19, [sim["testB"][n]["grain_f1"] for n in names], 0.36, color="#a9c8ee", label="other kind of simulation")
a.set_yticks(y, label)
a.set_xlabel("F1 of grains")
a.set_title("Simulated films", pad=48)
a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 0.98), fontsize=12)
gb = json.load(open(f"{out}/grainbot.json")) if Path(f"{out}/grainbot.json").exists() else None   # needs the GrainBot images
a = fig.add_subplot(gs[1, 8:12])
for k, (col, t) in enumerate(((GREY, "watershed"), (BLUE, "network"))):
    for i, px in enumerate(("256", "192", "128") if gb else ()):
        v = np.array(gb[px])[:, k]
        a.plot([i + (k - 0.5) * 0.3] * 7, v, "o", color=col, ms=5, alpha=0.5, mec="white")
        a.plot(i + (k - 0.5) * 0.3, v.mean(), "_", color=col, ms=22, mew=3, label=t if i == 0 else None)
a.set_xticks(range(3), ["full", "3/4", "1/2"])
a.set_xlabel("image scale")
a.set_ylabel("F1 of grains")
a.set_ylim(0, 1)
a.set_title("Real images with outlined grains\n(7 perovskite films, height only)")
a.legend(frameon=False, loc="lower left", ncol=2, fontsize=12)
fig.savefig("channels.png", dpi=62, bbox_inches="tight")

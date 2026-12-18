"""Error of the van der Waals gap against the blur of the image, one dot per image. python figure.py test METHOD=label ... -> outputs/1.20/gap_test.png"""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from data import *
from distances import errors
part = sys.argv[1]; H = [a.split("=") for a in sys.argv[2:]]; M = meta(); C = ("#257de0", "#f47230", "#00b894"); fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
for (h, name), c, mk in zip(H, C, "os^"):
    T = []
    for r in json.load(open(ROOT / f"outputs/1.20/{h}_{part}.json")):
        g, e, _ = errors(r)
        if (g == 3).any(): T.append((100 * float(M[r["i"]]["blur_sigma_A"]), e[g == 3].mean()))
    ax.plot(*np.array(T).T, mk, color=c, ms=7, mec="white", mew=1, label=name)
ax.axhline(0, color="#9c9c9c", lw=1); ax.set_xlabel("blur of the image (sigma, pm)", color="#666666"); ax.set_ylabel("error of the van der Waals gap, pm\n(true gap about 269 pm)", color="#666666"); ax.grid(axis="y", color="#e6e6e6", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors="#666666", length=0)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#c8c8c8"); ax.legend(frameon=False, loc="upper left", labelcolor="#191919"); fig.tight_layout(); fig.savefig(ROOT / f"outputs/1.20/gap_{part}.png")

"""Are the simulated images in the range of the real ones? Same truth-free statistics on both, and a picture."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channels import groove_contrast, height_watershed, odd_even, topo_explained
from data import load_all
from simulate import make

rng = np.random.default_rng(0)
stats = lambda z, h, lab: (odd_even(z), topo_explained(z, h), abs(groove_contrast(z, lab, rng, 10)[0]))
real = {k: np.stack([v["height"], v["amplitude"], v["phase"]]) for k, v in load_all().items()}
im, lab = make(60, "A", 900000)
rows = {"real": [], "sim": []}
for k, v in real.items():
    l = height_watershed(v[0])
    rows["real"].append([stats(z, v[0], l) for z in v] + [(l.max(),) * 3])
for v in im[:, [0, 2, 3]]:
    l = height_watershed(v[0])
    rows["sim"].append([stats(z, v[0], l) for z in v] + [(l.max(),) * 3])
for k, r in rows.items():
    r = np.array(r)
    for j, ch in enumerate(("height", "amplitude", "phase")):
        print(k, ch, "odd/even, topo R2, |groove contrast|: 5-50-95 %", np.percentile(r[:, j], [5, 50, 95], axis=0).round(2).T.tolist())
    print(k, "grains in the height watershed", np.percentile(r[:, 3, 0], [5, 50, 95]))
fig, ax = plt.subplots(4, 6, figsize=(24, 16))
for j, k in enumerate([("HfO2", 3), ("HZO", 3)]):
    for i in range(3):
        ax[i, j].imshow(real[k][i], cmap="gray", vmin=np.percentile(real[k][i], 1), vmax=np.percentile(real[k][i], 99))
    ax[0, j].set_title(f"real {k}")
for j in range(4):
    for i, c in enumerate((0, 2, 3, 1)):
        ax[i, j + 2].imshow(im[j, c], cmap="gray", vmin=-2.3, vmax=2.3)
    ax[0, j + 2].set_title("simulated")
for a in ax.ravel():
    a.axis("off")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=45)

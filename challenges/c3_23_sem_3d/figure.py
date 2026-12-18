"""Figure for the README: one held-out field of S2-a and of S2-d: our image, true height, the kit's example, our height.

    python figure.py 102"""
import json
import sys

import matplotlib
import numpy as np
from kit import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

seed = int(sys.argv[1])
rms = {(r["task"], r["seed"], r["method"]): r["height_rms_nm"] for r in map(json.loads, open(OUT / "scores.jsonl"))}
fig, ax = plt.subplots(2, 4, figsize=(17, 6.6), constrained_layout=True)
for row, (task, name, unit) in enumerate((("S2-a", "tin balls, 25 um wide", 1), ("S2-d", "silk paper, 50 um wide", 1000))):
    d, o, b = (np.load(OUT / f"plain_{m}{task}_{seed}.npz") for m in ("", "ours_", "baseline_"))
    h = (d["wd_ground_m"] + d["truth_offset_m"] - d["truth_wd_m"]) * 1e6
    fmt = lambda m: "RMS error %.0f nm" % rms[task, seed, "plain_" + m] if unit == 1 else "RMS error %.1f um" % (rms[task, seed, "plain_" + m] / 1000)
    level = lambda v: v + np.median(h - v)
    lim = dict(vmin=np.percentile(h, 0.5), vmax=h.max(), cmap="viridis")
    ax[row, 0].imshow(o["image"], cmap="gray")
    ax[row, 0].set_title(f"{task}, {name}\nimage in focus everywhere")
    ax[row, 1].imshow(h, **lim)
    ax[row, 1].set_title("true height")
    ax[row, 2].imshow(level(b["height_um"]), **lim)
    ax[row, 2].set_title("kit's example (sharpest frame per pixel)\n" + fmt("baseline"))
    im = ax[row, 3].imshow(level(o["height_um"]), **lim)
    ax[row, 3].set_title("ours\n" + fmt("ours"))
    fig.colorbar(im, ax=ax[row], label="height (um)", shrink=0.9)
for a in ax.ravel():
    a.axis("off")
fig.savefig("heights.png", dpi=90)

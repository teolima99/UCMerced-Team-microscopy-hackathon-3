"""Does the surface itself move? The step in height across the upper rim of the central grain, image by image.

In the GIF every vertical line of the height images has mean and slope close to zero: the scan lines (vertical here, scan angle 90 degrees)
were levelled one by one before the images were saved. So heights are compared only inside one vertical line, close to the rim.
Usage: python height.py decoded.npz height.png      (decoded.npz from decode.py)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path

import walls as W

LIM = (-28.4, 38.6)                            # nm, ends of the height colour bar of the GIF, read from its ticks (about 2 %); the same for all images
D = W.load(sys.argv[1]); h = LIM[0] + D["h"] * (LIM[1] - LIM[0]); v, m = D["v"], D["m"]
n, ny, nx = h.shape; px = lambda y: int(round(y / W.PX)) - 3          # 3 pixels of edge were cut
np.set_printoptions(linewidth=200, precision=1, suppress=True)

raw = LIM[0] + np.load(sys.argv[1])["HH_height"] * (LIM[1] - LIM[0]); t = np.arange(raw.shape[1]) * W.PX; t = t - t.mean()
line = lambda a: (a.mean(0).std(), (np.tensordot(t, a, (0, 0)) / (t @ t)).std())
print("levelling: spread of the line means (nm) and slopes (nm/um), image 38: vertical lines %.2f and %.2f, horizontal lines %.2f and %.2f" % (*line(raw[38]), *line(raw[38].T)))

# the rim: steepest fall of the height, upwards, in the mean of the last nine images
last, rim, step, inner = h[30:].mean(0), [], [], []
for x in range(px(6.2), px(9.2)):
    a = last[:, x]; y = np.arange(px(4.2), px(7.2)); j = y[np.argmax(a[y - 4] - a[y + 4])]; up = np.median(h[:, j + 5:j + 13, x], 1)
    rim.append((x, j)); step.append(np.median(h[:, j - 12:j - 4, x], 1) - up); inner.append(np.median(h[:, j - 50:j - 30, x], 1) - up)
step, inner, rim = np.array(step), np.array(inner), np.array(rim); s, middle = np.median(step, 0), np.median(inner, 0)
print("image, bias V, step nm:", " ".join(f"{i}:{b:g}:{q:.1f}" for i, (b, q) in enumerate(zip(v, s))))
print(f"mean of images 0-9: {s[:10].mean():.1f} nm; image 10: {s[10]:.1f}; image 11: {s[11]:.1f}; image 21: {s[21]:.1f}; mean of 22-38: {s[22:].mean():.1f} nm (range {s[22:].min():.1f} to {s[22:].max():.1f})")
print("thirds of the rim, left to right, images 0-9 -> 22-38:", [f"{a[:, :10].mean():.1f} -> {a[:, 22:].mean():.1f}" for a in np.array_split(step, 3)])
top = lambda a, b: np.concatenate([h[:, j - a:j - b, x] for x, j in rim], 1) > LIM[1] - .4
print("share of the pixels on the high side that reach the top of the colour scale (there the true step is larger), %, images 8-38:", " ".join(f"{100 * q:.0f}" for q in top(12, 4).mean(1)[8:]))
print("the same, 1.2 to 2 um below the rim (pixels at the top: %d):" % top(50, 30).sum(), " ".join(f"{i}:{q:.1f}" for i, q in enumerate(middle)))

yy, xx = np.mgrid[:ny, :nx]; P = np.c_[xx.ravel() + 3, yy.ravel() + 3] * W.PX
grain = Path([(5.7, 6.5), (7.2, 6.1), (8.5, 5.1), (9.3, 4.0), (8.7, 1.5), (6, 1), (3.8, 4.5), (4.6, 5.8)]).contains_points(P).reshape(ny, nx)
sw = 100 * (1 - m[:, grain].mean(1)); print(f"switched share of the grain: image 0 {sw[0]:.0f} %, 10 {sw[10]:.0f} %, 21 {sw[21]:.0f} %, 38 {sw[38]:.0f} %")

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}); f, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=(1, 1.2, 1.35)))
for a, i in ((ax[0], 0), (ax[1], 38)):
    c = a.imshow(h[i], origin="lower", cmap="afmhot", vmin=LIM[0], vmax=LIM[1], extent=[3 * W.PX, (nx + 3) * W.PX, 3 * W.PX, (ny + 3) * W.PX]); a.plot((rim[:, 0] + 3) * W.PX, (rim[:, 1] + 3) * W.PX, color="#2a9fd6", lw=2.5)
    a.set_title(f"Surface height, image {i}"); a.set_xlabel("x (µm)"); a.set_ylabel("y (µm)" if i == 0 else "")
plt.colorbar(c, ax=ax[1], label="height (nm)", fraction=.046)
a = ax[2]; a.fill_between(range(n), *np.percentile(step, (25, 75), axis=0), color="#2a9fd6", alpha=.25, lw=0, label="middle half of the vertical lines"); a.plot(s, "o-", color="#1b6f96", ms=4, label="just below the blue line (from image 18 at least this)"); a.plot(middle, "s-", color="#d9662b", ms=3, label="1.2 to 2 µm below it (never clipped)")
a.set_title("Height above the upper right grain"); a.set_xlabel("image (5.8 min each)"); a.set_ylabel("height difference (nm)"); a.set_ylim(-10, 95); b = a.twinx(); b.plot(v, color="#b08cc0", lw=1.3); b.set_ylim(-3.4, 32); b.set_yticks([0, 5, 10]); b.set_ylabel("tip bias (V), thin violet line", color="#8a5fa0")
a.legend(frameon=False, loc="upper left", fontsize=10); plt.tight_layout(); plt.savefig(sys.argv[2], dpi=90)

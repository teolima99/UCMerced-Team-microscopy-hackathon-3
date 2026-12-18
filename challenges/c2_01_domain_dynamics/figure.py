"""Main figure. Usage: python figure.py decoded.npz results_folder result.png"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import walls as W

D = W.load(sys.argv[1]); m, v = D["m"], D["v"]
Z = np.load(sys.argv[2] + "/maps.npz"); A = json.load(open(sys.argv[2] + "/analysis.json"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN = "#2a6fbb", "#d9662b", "#777777", "#2e8b57"
ext = [0, m.shape[2] * W.PX, 0, m.shape[1] * W.PX]
f, ax = plt.subplots(2, 2, figsize=(12, 10.4))

a = ax[0, 0]
a.imshow(D["h"][0], origin="lower", cmap="gray", extent=ext, vmin=np.percentile(D["h"][0], 2), vmax=np.percentile(D["h"][0], 98))
last = np.where(m.any(0), (len(v) - 1 - np.argmax(m[::-1], 0)).astype(float), np.nan)
c = a.imshow(last, origin="lower", cmap="viridis", extent=ext, interpolation="nearest")
plt.colorbar(c, ax=a, label="last frame in which the point had not switched", fraction=.046)
a.annotate("rim: line stays", (7.6, 6.2), (7.2, 8.3), arrowprops=dict(arrowstyle="->", color="w"), color="w")
a.annotate("front moves up", (6.0, 4.6), (5.0, .5), arrowprops=dict(arrowstyle="->", color="k", lw=1.5), color="k",
           bbox=dict(fc="w", ec="none", pad=2))
a.set_title("a  Where and when the domains switched", loc="left"); a.set_xlabel("x (µm)"); a.set_ylabel("y (µm)")

a = ax[0, 1]
p, t, s = Z["speed_of_each_wall,_ageing"][-1], Z["true"][-1], Z["start"]
img = np.zeros(s.shape, int); img[s] = 1; img[s & t & p] = 2; img[s & ~t & p] = 3; img[s & t & ~p] = 4; img[~s & t] = 0
a.imshow(img, origin="lower", extent=ext, interpolation="nearest", cmap=ListedColormap(["#f2f2f2", GREEN, "#b9c3cf", ORANGE, BLUE]), vmin=0, vmax=4)
for col, lab in ((GREEN, "switched, as forecast"), ("#b9c3cf", "not switched, as forecast"), (ORANGE, "switched, not forecast"), (BLUE, "forecast, but did not switch")):
    a.plot([], [], "s", color=col, label=lab)
a.legend(loc="lower left", frameon=False); a.set_title("b  Forecast of frame 38 made at frame 21 (second look)", loc="left"); a.set_xlabel("x (µm)")

a = ax[1, 0]
n = np.arange(1, len(v)); r = np.array(A["retreat_nm"])
a.plot(n, r, "-", color="#cccccc", lw=1); a.plot(n, r, "o", color=GREY, ms=4, label="all frames")
for b, col in ((8.5, BLUE), (9.0, ORANGE)):
    q = v[1:] == b; a.plot(n[q], r[q], "o-", color=col, ms=7, label=f"frames at {b:g} V")
q = A["laws"]["ageing"]["p"]; a.plot(n, q[0] * n ** -q[1], "k--", lw=1.2, label=f"frame number$^{{-{q[1]:.2f}}}$")
a.set_ylim(-2, 35); a.set_xlabel("frame number (5.8 min each)"); a.set_ylabel("mean retreat of the walls (nm per frame)")
a2 = a.twinx(); a2.plot(np.arange(len(v)), v, color="#b08cc0", lw=1); a2.set_ylim(0, 30); a2.set_yticks([0, 5, 10]); a2.set_ylabel("tip bias (V), thin violet line", color="#8a5fa0")
a.legend(frameon=False, loc="upper center"); a.set_title("c  Mean retreat, still walls included", loc="left")

a = ax[1, 1]
fr = np.arange(22, 39)
for k, col, lab in (("nothing_moves", GREY, "nothing moves"), ("one_constant_speed", "#c9a227", "one constant speed"), ("constant_speed_of_each_wall", BLUE, "constant speed of each wall"),
                    ("speed_of_each_wall,_ageing", ORANGE, "speed of each wall, ageing"), ("learned", GREEN, "learned")):
    w = (Z[k] != Z["true"]).sum((1, 2)) * W.PX ** 2
    a.plot(fr, w, color=col, lw=2, label=lab)
a.plot(fr, (Z["floor_(uses_the_answer)"] != Z["true"]).sum((1, 2)) * W.PX ** 2, "k:", lw=1.2, label="noise of the measured walls")
a.set_ylim(0); a.set_xlabel("frame"); a.set_ylabel("area forecast wrongly (µm²)"); a.legend(frameon=False); a.set_title("d  Error of the forecast, second look (low is good)", loc="left")
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=110)

"""Five simulated crystals (the organisers' and four new ones with other van der Waals gaps): columns found, and measured gap against true gap. Uses results/new_crystals* only.
python figure_crystals.py -> new_crystals.png.   Images shown: of the 10 images of a crystal, the sixth in order of blur (a fixed rule)."""
import json, pathlib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from compare import score, load, found, new
H = pathlib.Path(__file__).resolve().parent; z = np.load(new("gap")); c = z["info"][:, 0]; P = json.load(open(found("gap"))); _, L = load("gap")
M = [("atomap_start", "Atomap, started from our columns", "#f47230", "s-"), ("varied", "our network, varied crystals", "#257de0", "o-"), ("example_varied", "organisers' network, varied crystals", "#00906e", "D"), ("learned", "our network, one crystal", "#8a8a8a", "v--"), ("example", "organisers' network, one crystal", "#d62728", "X--")]; M = [m for m in M if m[0] in P]
Q = {h: score("gap", P[h]) for h, *_ in M}; G = {}
for h, q in Q.items():
    G[h] = np.array([[np.mean([r[w][r["k"] == 3].mean() for r, a in zip(q, c) if a == u]) for w in ("true", "got")] for u in np.unique(c)]); G[h] = G[h][G[h][:, 0].argsort()]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c8c8c8"}); fig = plt.figure(figsize=(13.5, 4.9), dpi=110); ax = [fig.add_axes(r) for r in ([.005, .13, .283, .78], [.295, .13, .283, .78], [.64, .13, .352, .78])]
for a, u in zip(ax, (1, 8)):
    k = np.flatnonzero(c == u); k = k[np.argsort(z["info"][k, 2])][5]; l = L[k]; o = l[l[:, 4] == 1, :2]; m = o[np.argmin(((o - 127.5) ** 2).sum(1))]; w = 37; t = G["varied"][{1: 0, 8: -1}[u], 0]
    a.imshow(z["I"][k].astype(float), cmap="gray", vmin=0, vmax=1.15); a.plot(*l[:, :2].T, "+", color="#ffd400", ms=17, mew=1.6, label="true position"); a.plot(*np.array(P["varied"][k]).T, "o", mfc="none", mec="#4da3ff", ms=14, mew=2.2, label="our network, varied crystals"); a.plot(*np.array(P["example"][k]).T, "x", color="#ff4d4d", ms=9, mew=2.4, label="organisers' network, one crystal")
    a.set_xlim(m[0] - w, m[0] + w); a.set_ylim(m[1] + w, m[1] - w); a.axis("off"); a.set_title(f"new crystal, true gap {t:.0f} pm")
    print("crystal", u, "image", k, "blur %.0f pm" % (100 * z["info"][k, 2]), "gap in this image: " + ", ".join("%s %.0f" % (h, Q[h][k]["got"][Q[h][k]["k"] == 3].mean()) for h in Q))
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.0, .0), ncol=3, frameon=False, fontsize=10, columnspacing=1.2)
a = ax[2]; a.plot([232, 306], [232, 306], color="#191919", lw=1.2, ls=":", label="right answer")
for h, n, col, s in M: a.plot(*G[h].T, s, color=col, ms=11.5 if s == "D" else 8.5, mec=col if s == "D" else "white", mfc="none" if s == "D" else col, mew=1.8 if s == "D" else 1, lw=1.8, label=n)
a.set_xlabel("true gap (pm)"); a.set_ylabel("measured gap (pm), mean of 10 images"); a.grid(color="#ececec"); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9.5, loc="upper left", labelspacing=.3); a.set_ylim(229, 331); a.set_title("does the measured gap follow the crystal?")
for s in ("top", "right"): a.spines[s].set_visible(False)
fig.savefig(H / "new_crystals.png")

"""python figure.py -> result.png (needs results/real_vacuum.csv, results/level_check.csv, results/level_curve.csv)"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scenes import simulate
from trust import LOOKS, TOL, Geometry, analyse
from holo_challenge.core import estimate, reconstruct

BLUE, ORANGE, GREY, RED = "#1f5fa8", "#d9822b", "#8a8a8a", "#b3261e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(12, 9.2), layout="constrained")

# a: one acquisition, replayed
g, a = Geometry(), ax[0, 0]
o, r, t = simulate(114, counts=15, visibility=0.35)
Do, Dr = np.array([g.spectrum(x) for x in o]), np.array([g.spectrum(x) for x in r])
rec = [reconstruct(i, j) for i, j in zip(o, r)]
n = np.arange(3, 17)
ours = [analyse(Do[:k], Dr[:k], g) for k in n]
kit = [estimate([q.phase for q in rec[:k]], [q.visibility for q in rec[:k]])["half_width_rad"] for k in n]
a.plot(n, np.array(kit) * 1e3, "o-", c=ORANGE, label="kit: from the spread of the repeats")
a.plot(n, [q["half"] * 1e3 for q in ours], "o-", c=BLUE, label="ours: noise beside the sideband, factor 1.96")
a.plot(n, [q["half"] * 1e3 * 2.394 / 1.96 for q in ours], ":", c=BLUE, lw=2, label="ours at the kit's stricter level, factor 2.39")
need = ours[1]["need"]
a.plot(np.linspace(3, 16), TOL * 1e3 * np.sqrt(need / np.linspace(3, 16)), "--", c=BLUE, lw=1, label=f"our forecast after 4 pairs: {need:.0f} pairs needed")
a.axhline(TOL * 1e3, c="k", lw=1); a.text(3, TOL * 1e3 - 8, "tolerance 30 mrad", fontsize=9)
for k in LOOKS: a.axvline(k, c="#e3e3e3", lw=6, zorder=0)
a.set(xlabel="object/reference pairs acquired", ylabel="95 % error bar (+- mrad)", ylim=(0, 190), title="a  One acquisition, two error bars")
a.legend(frameon=False, fontsize=9)

# b: accepted scenes at every strictness, 3600 new scenes
a = ax[0, 1]
d, p = pd.read_csv("results/level_curve.csv"), pd.read_csv("results/level_check.csv")
for name, lab, c in (("kit with forecast", "kit's rule with a forecast", ORANGE), ("ours", "ours", BLUE)):
    k = d[(d.method == name) & (d.bar_holds > 0.885)].sort_values("level")
    a.plot(k.bar_holds.values * 100, k.accepted.values * 100, "o-", c=c, ms=4, label=lab)
p = p[(p.scenes_from == "final") & (p.part == "all")].set_index("method")
for name, text, c, xy in (("kit with forecast, tuned to 95 % coverage", "kit, tuned on\nother scenes", ORANGE, (94.0, 20.5)), ("ours as published, 1.96 at every look", "ours, as used (1.96)", BLUE, (94.9, 37.5)),
                          ("ours at the kit's level", "ours at the\nkit's level (2.39)", BLUE, (96.5, 15))):
    x, y = p.bar_holds[name] * 100, p.accepted[name] * 100
    a.plot(x, y, "o", ms=12, mfc="none", mec=c, mew=2); a.annotate(text, (x, y), xytext=xy, fontsize=9, color=c, arrowprops=dict(arrowstyle="-", color=c, shrinkB=7))
a.axvline(95, c="k", lw=1); a.text(94.9, 11, "promised: 95 %", ha="right", fontsize=9)
a.set(xlim=(89, 99.5), ylim=(10, 42), xlabel="how often the error bar holds, accepted scenes (%)", ylabel="scenes accepted (%)", title="b  Accepted scenes at equal coverage, 3600 new scenes")
a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.06))

# c: confidence overlay
a = ax[1, 0]
o, r, t = simulate(101, counts=5, visibility=0.35)
weak = np.exp(-((np.indices((128, 128))[0] - 20) ** 2 + (np.indices((128, 128))[1] - 100) ** 2) / 2 / 22 ** 2)      # fringes fade in one corner
y, x = np.indices((128, 128)) / 128
rng = np.random.default_rng(5)
base = 2 * np.pi * 28 * x + 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
V = 0.35 * (1 - 0.97 * weak)
oo, rr = (rng.poisson(8 * (1 + V * np.cos(base + p)), size=(8, 128, 128)) for p in (t, 0))
q = analyse(np.array([g.spectrum(i) for i in oo]), np.array([g.spectrum(i) for i in rr]), g)
im = a.imshow(q["phase"], cmap="cividis", vmin=-0.6, vmax=0.6)
bad = q["sigma"] > 0.15
a.contourf(bad, levels=[0.5, 1.5], colors="none", hatches=["////"]); a.contour(bad, levels=[0.5], colors=RED, linewidths=1.5)
cs = a.contour(q["sigma"] * 1e3, levels=[50, 80], colors="w", linewidths=0.8); a.clabel(cs, fmt="%d mrad", fontsize=8)
for c0 in (16, 80): a.add_patch(plt.Rectangle((c0, 42), 32, 43, fill=False, ec="w", lw=1.5))
fig.colorbar(im, ax=a, label="phase (rad)", shrink=0.8); a.set_xticks([]); a.set_yticks([])
a.set_title("c  Phase map; hatched = do not trust")

# d: real vacuum holograms
a = ax[1, 1]
v = pd.read_csv("results/real_vacuum.csv")
for grp, c, mk in (("Counting-dose10", BLUE, "o"), ("Counting-dose20", BLUE, "s"), ("Linear-dose10", ORANGE, "o"), ("Linear-dose20", ORANGE, "s")):
    k = v[v.group == grp]
    a.plot(k.predicted_sigma.values * 1e3, k.measured_rms.values * 1e3, mk, c=c, mfc="none" if mk == "s" else c, label=grp.replace("-", ", "))
z = np.array([9, 260]); a.plot(z, z, "k", lw=1); a.text(60, 45, "prediction = measurement", rotation=0, fontsize=9)
a.set(xscale="log", yscale="log", xlabel="error predicted from one pair (mrad, 1 sigma)", ylabel="measured departure from zero (mrad, rms of 60 places)", title="d  Real vacuum holograms, 0.1 to 10 s")
a.legend(frameon=False, fontsize=9)
fig.savefig("result.png", dpi=130)

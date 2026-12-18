"""One figure: simulated test (known truth) on top, the two measured series below."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import match

sim = json.load(open("results_sim.json"))
real = json.load(open("results_real.json"))
none = json.load(open("results_none.json"))
G = sim["groups"]
fig = plt.figure(figsize=(15, 11.2))
gs = fig.add_gridspec(3, 12, height_ratios=[1.15, 1, 1], hspace=0.5, wspace=0.9)

# --- simulated test
ax = fig.add_subplot(gs[0, 0:3])
t = sim["test"]
vals = [1 / len(G), t["single"]["top1"], t["series"]["top1"]]
err = [[0, 0]] + [[t[k]["top1"] - t[k]["top1_ci"][0], t[k]["top1_ci"][1] - t[k]["top1"]] for k in ("single", "series")]
ax.bar(["chance", "closest\nimage only", "height\nseries (6)"], vals, yerr=np.array(err).T, color=["#bbbbbb", "#7f9fc4", "#1f4e8c"], capsize=4)
for i, v in enumerate(vals):
    ax.text(i, 0.03, f"{v:.2f}", ha="center", color="w" if i else "k", fontweight="bold")
ax.set_ylim(0, 1.05); ax.set_ylabel("side group right (top-1)")
ax.set_title(f"A  Simulated test, {t['series']['n']} series,\n8 cores not used for calibration", fontsize=10)

ax = fig.add_subplot(gs[0, 4:7])
for key, col in (("single", "#7f9fc4"), ("series", "#1f4e8c")):
    b = np.array(t[key]["bins"])
    ax.plot(b[:, 2], b[:, 3], "o-", color=col, label=f"{'closest image only' if key == 'single' else 'height series'} (gap {t[key]['ece']:.2f})")
    for _, n, c, a in b:
        ax.text(c, a + 0.04, int(n), fontsize=7, color=col, ha="center")
ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.set_xlabel("stated confidence"); ax.set_ylabel("share right"); ax.set_xlim(0, 1.03); ax.set_ylim(0, 1.1)
ax.legend(fontsize=8, loc="lower right"); ax.set_title("B  Is the confidence honest? Simulated test\n(small numbers: how many series)", fontsize=10)

ax = fig.add_subplot(gs[0, 8:12])
C = np.array(t["series"]["confusion"])
ax.imshow(C, cmap="Blues")
ax.set_xticks(range(len(G)), G, rotation=60, fontsize=8); ax.set_yticks(range(len(G)), G, fontsize=8)
for i in range(len(G)):
    for j in range(len(G)):
        if C[i, j]:
            ax.text(j, i, C[i, j], ha="center", va="center", fontsize=7, color="w" if C[i, j] > C.max() / 2 else "k")
ax.set_xlabel("chosen"); ax.set_ylabel("true side group"); ax.set_title("C  Which groups are confused (simulated)", fontsize=10)


def show_real(row, key, meas_file, title, picks):
    cands = real[key]
    meas = np.load(meas_file)
    best = cands[0]
    stack = np.load("sims/real_" + best["name"].split(" (")[0].replace(" ", "_").replace("'", "").replace(",", "") + ".npy")
    pose = best["pose"]
    if "heights" in pose:
        idx = pose["heights"]
    else:
        idx = (pose["closest"] - np.round(np.array(real[key + " dz"]) / 0.1).astype(int)).tolist()
    rot = match._rot(stack, pose["angle"], pose["mirror"])
    left = gs[row, 0:7].subgridspec(1, 6, wspace=0.06)
    for j, h in enumerate(picks):
        a = fig.add_subplot(left[0, 2 * j]); a.imshow(meas[h], cmap="gray", origin="lower"); a.axis("off")
        a.set_title(("measured\n" if j == 0 else "\n") + f"image {h}", fontsize=8)
        a = fig.add_subplot(left[0, 2 * j + 1]); a.imshow(rot[idx[h]], cmap="gray", origin="lower"); a.axis("off")
        a.set_title(("simulated, best candidate\n" if j == 0 else "\n") + f"tip {8.15 - 0.1 * idx[h]:.2f} A", fontsize=8)
    a = fig.add_subplot(gs[row, 8:12])
    names = [c["name"] for c in cands][::-1]; sc = [c["score"] for c in cands][::-1]; pr = [c["confidence"] for c in cands][::-1]
    a.barh(names, sc, color=["#1f4e8c" if n == cands[0]["name"] else "#9db4d0" for n in names])
    for i, (s, p) in enumerate(zip(sc, pr)):
        a.text(s + 0.003, i, f"{s:.3f}", va="center", fontsize=8)
    a.set_xlim(min(sc) - 0.05, max(sc) + 0.09); a.set_xlabel("agreement with the series (mean correlation; axis does not start at 0)")
    a.tick_params(axis="y", labelsize=8)
    a.set_title(title + f"\nall below {none['threshold']:.2f}, the refusal limit set in simulation", fontsize=10)


show_real(1, "PTCDA", "sims/real_meas_ptcda.npy", "D  PTCDA on Ag(111), 15 measured heights", [2, 7, 11])
show_real(2, "TOAT-Cl-2Br", "sims/real_meas_toat.npy", "E  TOAT-Cl-2Br on Au(111), 18 measured heights", [15, 8, 0])
fig.savefig("result.png", dpi=110, bbox_inches="tight")
print("saved result.png")

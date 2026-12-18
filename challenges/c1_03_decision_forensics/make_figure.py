"""python make_figure.py DATA_DIR OUT.png"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loader import load_all
from evaluate import START
D, OUT = sys.argv[1], sys.argv[2]
R = json.load(open(D + "/results.json")); T = load_all(D + "/raw")
keys = list(R); col = {"sparse_logit": "#1f77b4", "best_single_feature": "#ff7f0e"}
fig = plt.figure(figsize=(14, 8.5)); gs = fig.add_gridspec(2, 6, hspace=0.5, wspace=0.9)
ax = fig.add_subplot(gs[0, :4]); x = np.arange(len(keys))
for j, (m, lab) in enumerate([("sparse_logit", "our model (conditional logit)"), ("best_single_feature", "best single rule")]):
    v = np.array([R[k]["forward"][m]["top1"] for k in keys]); ci = np.array([R[k]["forward"][m]["top1_ci"] for k in keys])
    ax.bar(x + (j - .5) * .38, v, .38, yerr=[v - ci[:, 0], ci[:, 1] - v], color=col[m], label=lab, capsize=2)
    ax.plot(x + (j - .5) * .38, [R[k]["blocks_uses_later_steps"][m]["top1"] for k in keys], "D", mfc="none", mec="0.35", ms=5, label="secondary test, also learns from later steps" if j else None)
ax.axhline(.05, color="k", ls="--", lw=1, label="chance, 5 %"); ax.set_xticks(x); ax.set_xticklabels(keys, rotation=30, ha="right")
ax.set_ylabel("share of next choices guessed right"); ax.set_title("A  Forward in time: learn from past choices, predict the next (lines: 95 % interval)", fontsize=11); ax.legend(fontsize=8)
ax = fig.add_subplot(gs[0, 4:]); feats = ["level", "rough", "grad", "curv", "d_prev", "d_min", "novelty", "sim_best", "list_idx", "img_x", "img_y", "img_r"]
for j, k in enumerate(keys[:3]):
    f = R[k]["final"]; ys = [feats.index(a) for a in f["w"]]
    ax.errorbar([f["w"][a] for a in f["w"]], np.array(ys) + (j - 1) * .22, xerr=np.abs(np.array([f["ci"][a] for a in f["w"]]).T - [[f["w"][a] for a in f["w"]]] * 2), fmt="o", label=k, capsize=2)
ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("weight per within-step SD (95% bootstrap CI)"); ax.set_title("B  GPT runs: weights, all 100 steps", fontsize=10); ax.legend(fontsize=8)
for j, k in enumerate(keys[:3]):
    ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2]); oof = np.load(D + f"/forward_{k}.npy")[0][START:]
    y = np.array([T[k][i]["selected_candidate"] for i in range(START, 100)])
    rank = (oof > oof[np.arange(len(y)), y][:, None]).sum(1) + 1
    ax.hist(rank, bins=np.arange(.5, 21.5, 1), color="#1f77b4"); ax.axhline(len(y) / 20, color="k", ls="--", lw=1)
    ax.set_xlabel("rank the model gave the actual pick (1 = predicted)"); ax.set_ylabel("steps"); ax.set_title(f"{'CDE'[j]}  {k}: forward ranks (dashed = chance)", fontsize=9)
plt.savefig(OUT, dpi=140, bbox_inches="tight")

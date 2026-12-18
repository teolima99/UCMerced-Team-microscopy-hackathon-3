"""python run.py DATA_DIR  -> results.json. Headline = forward test (learn from the past, predict the next choice). DATA_DIR has raw/*.pkl and cand_pos.npz (see README)."""
import sys, json, numpy as np
from loader import load_all
from features import build, ALL
from model import forward_select, fit
from evaluate import *
D = sys.argv[1]
P = np.load(D + "/cand_pos.npz"); T = load_all(D + "/raw")
res = {}
for k in T:
    X, y = build(T[k], P[k])
    n = len(y); late = np.arange(START, n)
    Po, info = predict_models(X, y, forward_splits(n)); Pb, _ = predict_models(X, y, block_splits(n))
    pack = lambda P, idx: (lambda sc, ci: {m: dict(top1=sc[m][0], top3=sc[m][1], ll=sc[m][2], top1_ci=ci[m][:, 0].tolist(), ll_ci=ci[m][:, 2].tolist()) for m in sc})(score(P, y, idx), boot_ci(P, y, idx))
    mask, lam = forward_select(X, y)
    w = fit(X, y, lam, mask); W = param_boot(X, y, mask, lam)
    hist = np.bincount(y, minlength=20); chi = ((hist - 5) ** 2 / 5).sum()
    res[k] = dict(
        forward=pack(Po, late), gain_over_rule=paired_gain(Po, y, late),
        forward_by_period={f"{a}-{b - 1}": {m: score(Po, y, np.arange(a, b))[m][0] for m in Po} for a, b in ((20, 60), (60, 100))},
        blocks_uses_later_steps=pack(Pb, np.arange(n)), blocks_same_steps=pack(Pb, late),
        forward_selected={a: int(sum(ALL.index(a) in m for m in info["sel"])) for a in ALL}, forward_rule={f"{'+' if s > 0 else '-'}{ALL[f]}": info["rule"].count((f, s)) for f, s in sorted(set(info["rule"]))},
        final=dict(mask=[ALL[f] for f in mask], lam=lam, w={ALL[f]: float(w[f]) for f in mask},
                   ci={ALL[f]: np.percentile(W[:, f], [2.5, 97.5]).tolist() for f in mask}),
        full_w={a: float(v) for a, v in zip(ALL, fit(X, y, 3.0))}, pos_chi2=float(chi), hist=hist.tolist())
    np.save(D + f"/forward_{k}.npy", np.stack([Po["sparse_logit"], Po["best_single_feature"]]))
    print(k, "FORWARD", {m: (round(v["top1"], 3), round(v["top3"], 3)) for m, v in res[k]["forward"].items()}, "gain over rule", res[k]["gain_over_rule"],
          "| BLOCKS", {m: round(v["top1"], 3) for m, v in res[k]["blocks_uses_later_steps"].items()}, res[k]["final"]["w"], flush=True)
json.dump(res, open(D + "/results.json", "w"), indent=1)

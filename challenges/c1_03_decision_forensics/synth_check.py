"""Planted-truth check: simulate agents with KNOWN rewards on the real candidate sets, run the same pipeline, compare recovered weights.
python synth_check.py DATA_DIR"""
import sys, json, numpy as np
from loader import load_all
from features import step_features, ALL
from model import forward_select, fit
from evaluate import predict_models, forward_splits, score, START
D = sys.argv[1]
P = np.load(D + "/cand_pos.npz"); T = load_all(D + "/raw")["gpt0"]
truths = {
    "A: 2*level - 1.5*d_min (softmax)": ({"level": 2.0, "d_min": -1.5}, 1.0),
    "B: 1.5*rough + 1*novelty - 0.5*d_prev (softmax)": ({"rough": 1.5, "novelty": 1.0, "d_prev": -0.5}, 1.0),
    "C: -rough (deterministic argmax)": ({"rough": -1.0}, None),
    "D: list position only, 0.15*idx (softmax)": ({"list_idx": 0.15}, 1.0),
}
out = {}
for name, (wd, temp) in truths.items():
    rs = np.random.RandomState(7); wv = np.zeros(len(ALL))
    for a, v in wd.items(): wv[ALL.index(a)] = v
    n = 100; X = np.zeros((n, 20, len(ALL))); y = np.zeros(n, int); pp, pxy = [], []
    for i in range(n):
        Pt = np.array(T[i]["patches"], float); xy = P["gpt0"][i].astype(float)
        X[i] = step_features(Pt, xy, pp, pxy); s = X[i] @ wv
        if temp is None: y[i] = int(np.argmax(s))
        else:
            p = np.exp(s - s.max()); p /= p.sum(); y[i] = rs.choice(20, p=p)
        pp.append(Pt[y[i]]); pxy.append(xy[y[i]])
    Po, info = predict_models(X, y, forward_splits(n)); late = np.arange(START, n); sc = score(Po, y, late)
    mask, lam = forward_select(X, y); w = fit(X, y, lam, mask)
    oracle = (np.argmax(X @ wv, 1) == y)[late].mean()
    out[name] = dict(true=wd, found={ALL[f]: round(float(w[f]), 2) for f in mask},
                     top1={m: round(float(v[0]), 2) for m, v in sc.items()}, oracle_top1=round(float(oracle), 2))
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(D + "/synth_check.json", "w"), indent=1)

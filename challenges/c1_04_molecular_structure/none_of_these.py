"""'None of these': refuse to name a structure when even the best candidate agrees too little.
Uses the scores already computed. 'Open' case = the true side group is removed from the candidate list.
The threshold is set on the calibration cores (10 % of complete lists refused) and tested on the other cores."""
import json
import os

import numpy as np

import library as L

G = list(L.GROUPS)


def best_scores(rows):
    S = np.array([r["series"] for r in rows]); y = np.array([G.index(r["truth"]) for r in rows])
    closed = S.max(1)
    S_open = S.copy(); S_open[np.arange(len(y)), y] = -np.inf
    return closed, S_open.max(1)


def auc(pos, neg):                      # chance that a complete list scores higher than an incomplete one
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


rows = json.load(open("scores_sim.json"))
cal_c, cal_o = best_scores([r for r in rows if r["core"] in L.CORES_CAL])
test_c, test_o = best_scores([r for r in rows if r["core"] in L.CORES_TEST])
tau = float(np.percentile(cal_c, 10))
res = dict(threshold=tau,
           test=dict(n=len(test_c), refused_complete_list=float(np.mean(test_c < tau)), refused_incomplete_list=float(np.mean(test_o < tau)),
                     auc=auc(test_c, test_o), median_drop_when_truth_removed=float(np.median(test_c - test_o)),
                     best_complete=test_c.tolist(), best_incomplete=test_o.tolist()))
if os.path.exists("scores_hard.json"):
    hc, ho = best_scores(json.load(open("scores_hard.json")))
    res["hard_tip"] = dict(n=len(hc), refused_complete_list=float(np.mean(hc < tau)), refused_incomplete_list=float(np.mean(ho < tau)), auc=auc(hc, ho))
if os.path.exists("results_core.json"):        # the gross case: the true aromatic core is missing from the list of bare cores
    cr = json.load(open("results_core.json")); C = cr["cores"]

    def core_best(sel):
        S = np.array([r["scores"] for r in cr["rows"] if r["core"] in sel]); y = np.array([C.index(r["core"]) for r in cr["rows"] if r["core"] in sel])
        closed = S.max(1); S[np.arange(len(y)), y] = -np.inf
        return closed, S.max(1)
    cc, co = core_best(L.CORES_CAL); tc, to = core_best(L.CORES_TEST)
    tau_core = float(np.percentile(cc, 10))
    res["core_missing"] = dict(threshold=tau_core, n=len(tc), refused_complete_list=float(np.mean(tc < tau_core)),
                               refused_incomplete_list=float(np.mean(to < tau_core)), auc=auc(tc, to),
                               median_drop_when_truth_removed=float(np.median(tc - to)))
real = json.load(open("results_real.json"))
res["measured"] = {k: dict(best=real[k][0]["name"], score=real[k][0]["score"], answer="none of these" if real[k][0]["score"] < tau else real[k][0]["name"])
                   for k in ("PTCDA", "TOAT-Cl-2Br")}
json.dump(res, open("results_none.json", "w"), indent=1)
print(json.dumps({k: ({a: b for a, b in v.items() if not a.startswith("best_")} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))

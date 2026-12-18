"""Specimen-held-out evaluation. python run.py DATA OUT [seed] [first]   (first = our first version, the blind result; DATA = the starter's processed folder)"""
import itertools, json, pathlib, sys
import numpy as np, pandas as pd
from reliable_sem.core import Dataset, Replay, iou
from method import Estimator, LADDER, blocks, decide

TOL = 5.0                                            # points; the starter's tolerance, fixed before any score was seen
FIXED = {"low BSE": 1, "low BSE + low SE": 2, "low BSE + SE, high BSE": 3, "all four views": 4}


def evaluate(data, seed=0, tol=TOL, flat=True):
    d = Dataset(data); cache = {}; steps, traces = [], []
    subsets = [LADDER[:n] for n in range(1, 5)] + [("bse_low", "bse_high"), ("bse_high",), ("se_low",), ("se_high",)]; masks = {}
    for held, train, test in d.folds():
        est = Estimator(train, d.image, d.label, seed, cache, flat); mean = 100 * np.mean([d.label(r["roi"]).mean() for r in train])
        for r in test:                               # decisions first, the label is opened afterwards; the first version had only rule A (no stop_if_useless)
            t = decide(Replay(r, d.image), r["roi"], est, tol, stop_if_useless=flat); truth = 100 * d.label(r["roi"]).mean()
            traces += [dict(specimen=held, roi=r["roi"], **x, reference=truth, error=abs(x["fraction"] - truth)) for x in t]
            for v in subsets:
                f, u, p = est.estimate(r["roi"], v); k = est.model(v)[1]; y = blocks(d.label(r["roi"])).mean((2, 3)) > 0.5
                if v in (("bse_low",), ("bse_high",)): masks[r["roi"] + "__" + v[0]] = p > 0.5
                cost = sum(r["views"][x]["dwell_s"] for x in v) * 1e6 * np.prod(r["crop_yxhw"][-2:])
                steps.append(dict(specimen=held, roi=r["roi"], views="+".join(v), n=len(v), ladder=v == LADDER[:len(v)], fraction=f, bound=u, ambiguous=u / max(k), typical=u / max(k) * np.mean(k),
                                  reference=truth, error=abs(f - truth), iou=iou(p > 0.5, y), cost=cost, training_mean=mean,
                                  calibration_error=est.model(v)[2]))
    return pd.DataFrame(steps), pd.DataFrame(traces), masks


def score(rows, tol=TOL):
    """rows: one per region with error, cost, accepted. Mean over regions, then over specimens."""
    g = [x for _, x in rows.groupby("specimen")]; acc = [x[x.accepted] for x in g]
    per = [a.error.mean() if len(a) else np.nan for a in acc]
    return dict(mae=float(np.nanmean(per)) if any(len(a) for a in acc) else np.nan, per_specimen=[round(float(v), 2) for v in per],
                coverage=float(np.mean([len(a) / len(x) for a, x in zip(acc, g)])), wrong_stops=int(sum((a.error > tol).sum() for a in acc)),
                accepted=int(sum(map(len, acc))), cost=float(np.mean([x.cost.mean() for x in g])) / 2**20)


def policies(steps, tol=TOL):
    """Replays every policy from the table of ladder steps (same numbers as decide())."""
    L = steps[steps.ladder]; at = {(r.roi, r.n): r for r in L.itertuples()}; rois = list(dict.fromkeys(L.roi)); spec = {r.roi: r.specimen for r in L.itertuples()}
    row = lambda roi, n, ok=True: dict(specimen=spec[roi], roi=roi, depth=n, error=at[roi, n].error, cost=at[roi, n].cost, accepted=ok)
    out = {"training mean": pd.DataFrame([dict(row(r, 1), error=abs(at[r, 1].training_mean - at[r, 1].reference), cost=0.) for r in rois])}
    for name, n in FIXED.items(): out[name] = pd.DataFrame([row(r, n) for r in rois])
    helps = lambda r, n: any(at[r, m].calibration_error < at[r, n].calibration_error for m in range(n + 1, 5))
    for name, useless in (("rule A: all views before abstaining", False), ("rule B: stop when views do not help", True)):
        own = []
        for r in rois:
            n = next(n for n in range(1, 5) if at[r, n].bound <= tol or n == 4 or (useless and not helps(r, n))); own.append(row(r, n, at[r, n].bound <= tol))
        out[name] = own = pd.DataFrame(own)
    res = {k: score(v, tol) for k, v in out.items()}
    # random: the same depths and the same number of accepted regions, given to the regions of a specimen in every possible order
    folds = []
    for s, g in own.groupby("specimen"):
        folds.append([[row(r, *da) for r, da in zip(g.roi, perm)] for perm in itertools.permutations(list(zip(g.depth, g.accepted)))])
    rng = np.random.default_rng(0)
    draws = [score(pd.DataFrame(sum((f[rng.integers(len(f))] for f in folds), [])), tol) for _ in range(1000)]
    res["random, same budget and coverage as B"] = dict(mae=float(np.nanmean([x["mae"] for x in draws])), mae_5_95=np.nanpercentile([x["mae"] for x in draws], [5, 95]).round(2).tolist(),
        coverage=draws[0]["coverage"], accepted=draws[0]["accepted"], wrong_stops=float(np.mean([x["wrong_stops"] for x in draws])), cost=float(np.mean([x["cost"] for x in draws])),
        share_at_least_as_good=float(np.mean([x["mae"] <= res["rule B: stop when views do not help"]["mae"] for x in draws])))
    best = [row(r, next((n for n in range(1, 5) if at[r, n].error <= tol), 4), any(at[r, n].error <= tol for n in range(1, 5))) for r in rois]
    res["perfect stopping (needs the answer)"] = score(pd.DataFrame(best), tol)
    for k, v in res.items():                         # 95 % interval from the 3 specimens (Student t, 2 degrees of freedom)
        if v.get("coverage") == 1: s = np.array(v["per_specimen"]); v["interval"] = (s.mean() + np.array([-1, 1]) * 4.303 * s.std(ddof=1) / 3**0.5).round(1).tolist()
    return res, own


if __name__ == "__main__":
    data, out = sys.argv[1], pathlib.Path(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 0; out.mkdir(parents=True, exist_ok=True)
    steps, traces, masks = evaluate(data, seed, flat="first" not in sys.argv); np.savez_compressed(out / f"masks_{seed}.npz", **masks); steps.to_csv(out / f"steps_{seed}.csv", index=False); traces.to_csv(out / f"decision_trace_{seed}.csv", index=False)
    res, _ = policies(steps); (out / f"summary_{seed}.json").write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print(pd.DataFrame(res).T.to_string()); print(traces.round(2).to_string())
    print(steps.groupby("views")[["error", "bound", "iou"]].mean().round(2)); print("bound holds:", (steps.error <= steps.bound).groupby(steps.views).mean().round(2).to_dict())

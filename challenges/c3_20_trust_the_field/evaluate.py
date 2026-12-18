"""python evaluate.py SPLIT REPEATS EXTRA OUT.csv [WORKERS]     all methods on the same holograms
   python evaluate.py stress SEEDS OUT.csv [WORKERS] [FIRST]    scenes that break the kit's assumptions"""
import csv, sys
from multiprocessing import Pool
import numpy as np
from scenes import STRESS, scene_list, simulate, stress
from trust import LOOKS, TOL, Geometry, analyse, decide
from holo_challenge.core import estimate, measurement, metrics, reconstruct

GEO = Geometry()
ALPHAS, VIS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.45), (0.0, 0.02, 0.04, 0.06, 0.08, 0.12)


def record(tag, name, n, decision, reason, value, half, phase, truth, extra=None):
    tv = measurement(truth)
    m = metrics(phase, truth)
    return dict(tag, method=name, pairs=n, decision=decision, reason=reason, error=abs(value - tv), signed=value - tv, half=half, covers=int(abs(value - tv) <= half),
                phase_rmse=m["phase_rmse_rad"], grad_rmse=m["gradient_rmse_rad_per_pixel"], **(extra or {"need": "", "snr": "", "flags": ""}))


def methods(objects, references, truth, tag, counts):
    rows, phases, vis = [], [], []
    for o, r in zip(objects, references):
        k = reconstruct(o, r); phases.append(k.phase); vis.append(k.visibility)
    avg = {n: np.mean(phases[:n], axis=0) for n in LOOKS}
    base = {n: estimate(phases[:n], vis[:n]) for n in LOOKS}

    def gate(name, alpha, mv, count_rows=True):
        for n in LOOKS:
            e = estimate(phases[:n], vis[:n], alpha=alpha, min_visibility=mv)
            if e["decision"] != "acquire_more":
                break
        d = e["decision"] if e["decision"] != "acquire_more" else "invalid"
        return n, d, e
    for name, n in (("fixed 4 pairs", 4), ("fixed 16 pairs", 16)):
        rows.append(record(tag, name, n, "accept", "", base[n]["estimate_rad"], base[n]["half_width_rad"], avg[n], truth))
    for a in ALPHAS:
        for mv in VIS:
            n, d, e = gate("", a, mv)
            kit = a == 0.05 and mv == 0.08
            rows.append(record(tag, "kit gate" if kit else f"gate a={a} v={mv}", n, d, "", e["estimate_rad"], e["half_width_rad"], avg[n], truth))
    Do = np.array([GEO.spectrum(x) for x in objects]); Dr = np.array([GEO.spectrum(x) for x in references])
    look = {n: analyse(Do[:n], Dr[:n], GEO) for n in LOOKS}
    pois = {n: analyse(Do[:n], Dr[:n], GEO, noise="poisson", counts=float(np.mean(objects))) for n in LOOKS}
    for name, res, early in (("ours", look, True), ("ours, no early stop", look, False), ("ours, Poisson noise assumed", pois, True)):
        for n in LOOKS:
            d, why = decide(res[n], n, early=early)
            if d != "acquire_more":
                break
        r = res[n]
        rows.append(record(tag, name, n, d, why, r["value"], r["half"], r["phase"], truth, dict(need=round(r["need"], 2), snr=round(r["snr"], 2), flags="|".join(r["flags"]))))
    for n in LOOKS:                                     # every look, whatever the decision: for calibration of error bars
        r = look[n]
        rows.append(record(tag, f"ours at {n}", n, "accept", "", r["value"], r["half"], r["phase"], truth, dict(need=round(r["need"], 2), snr=round(r["snr"], 2), flags="|".join(r["flags"]))))
        rows.append(record(tag, f"kit at {n}", n, "accept", "", base[n]["estimate_rad"], base[n]["half_width_rad"], avg[n], truth))
    return rows


def one(job):
    if job[0] == "stress":
        _, kind, seed, c = job
        o, r, truth = stress(kind, seed, counts=c)
        return methods(o, r, truth, dict(group=f"{kind}, {c} counts", condition=-1, seed=seed, counts=c, visibility=0.35), c)
    group, cond, seed, c, v = job
    o, r, truth = simulate(seed, counts=c, visibility=v)
    return methods(o, r, truth, dict(group=group, condition=cond, seed=seed, counts=round(c, 3), visibility=round(v, 4)), c)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "stress":
        jobs, out, w = [("stress", k, (int(a[4]) if len(a) > 4 else 5000) + s, c) for c in (15, 50) for k in STRESS for s in range(int(a[1]))], a[2], int(a[3]) if len(a) > 3 else 2
    else:
        jobs, out, w = scene_list(a[0], int(a[1]), int(a[2])), a[3], int(a[4]) if len(a) > 4 else 2
    with Pool(w) as p, open(out, "w", newline="") as f:
        wr = None
        for rows in p.imap(one, jobs, chunksize=4):
            if wr is None:
                wr = csv.DictWriter(f, rows[0].keys()); wr.writeheader()
            wr.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print(len(jobs), "scenes ->", out)

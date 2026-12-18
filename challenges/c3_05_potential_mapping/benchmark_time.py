"""Sampling policies on many random surfaces with known energy, compared at equal measurement time.

python benchmark_time.py dev    settings of the focused policy, number of lateral functions, width of the intervals
python benchmark_time.py test   other surfaces, two noise seeds each, with the settings in settings.json
Surfaces 0-9 of each family are development, 100-119 test. One row per run and time in outputs/c3_05/<stage>.csv.
"""
import csv
import json
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from surfaces import HERE, ROOT, Surface, simulator, write_h5
from policies import FIRST_SCHEDULE, LOW_SCHEDULE, posterior_at, run
from reconstruct import grid

OUT = ROOT / "outputs/c3_05"
TIMES = (3., 4.5, 6., 8.2, 11., 16.5)      # s of simulated training time; 8.2 and 16.5 are the times of the first version's main runs
T_MAIN = (8.2, 16.5)
HEIGHTS = np.array([0, .3, .7, 1.4, 3, 6])  # as in the first version's benchmark
MULT = np.round(np.geomspace(.05, 8, 80), 4)
SCHEDULES = dict(first_version=FIRST_SCHEDULE, low=LOW_SCHEDULE)


def score(basis, post, n, truth, p):
    r = dict(targets=n)
    cov = {}
    for c in ("total", "apex", "bulk", "df"):
        m, s = post.predict(basis.frequency(p) if c == "df" else basis.energy(p, c))
        e = m - truth[c]
        r[c] = float(np.sqrt(np.mean(e ** 2))) * (1 if c == "df" else 1e3)
        cov[c] = [float(np.mean(np.abs(e) <= 1.96 * k * s)) for k in MULT]
        r["cover_" + c] = float(np.mean(np.abs(e) <= 1.96 * s))
        r["sd_" + c] = float(np.mean(s)) * (1 if c == "df" else 1e3)
        if c in ("total", "apex"):           # lateral contrast only: the mean of every plane removed
            q = e.reshape(-1, len(HEIGHTS))
            r["contrast_" + c] = float(np.sqrt(np.mean((q - q.mean(0)) ** 2))) * 1e3
    return r, cov


def surface_job(job):
    fam, sid, seeds, configs = job
    surf = Surface(sid, fam)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        arrays = write_h5(Path(d) / "s.h5", surf)
        for cfg in configs:
            for seed in seeds:
                kw = {k: v for k, v in cfg.items() if k not in ("name", "times")}
                kw["schedule"] = SCHEDULES[kw.get("schedule", "first_version")]
                t0 = time.time()
                with simulator(Path(d) / "s.h5", arrays) as sim:
                    basis, acq = run(sim, T=max(cfg["times"]), seed=1000 * sid + seed, **kw)
                    bad = sum(not o["valid"] for o in acq.obs)
                    p, _ = grid(sim.get_bounds(), 31, HEIGHTS)
                truth = surf.values(p)
                for t in cfg["times"]:
                    post, n = posterior_at(basis, acq, t, kw.get("xy_overhead", 0.))
                    r, cov = score(basis, post, n, truth, p)
                    rows.append(dict(family=fam, surface=sid, seed=seed, config=cfg["name"], centers=kw["centers"], T=t, **r,
                                     invalid=bad, wall_s=round(time.time() - t0, 2), coverage_curve=json.dumps(cov)))
    return rows


def online(policy, centers, name=None, **kw):
    return dict(name=name or policy, policy=policy, centers=centers, times=TIMES, **kw)


def per_time(policy, centers, name=None, **kw):
    """Policies whose plan depends on the budget need one run for every budget."""
    return [dict(name=name or policy, policy=policy, centers=centers, times=(t,), **kw) for t in T_MAIN]


def focus_configs(centers):
    out = []
    for sch in ("first_version", "low"):
        for f in (.25, .5, .77):
            for w in (0., .45):
                out += per_time("focused", centers, f"focused {sch} {f} {w}", schedule=sch, focus=f, near_weight=w)
    return out


def main():
    stage = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "dev":
        ids, seeds, configs = range(10), (0,), []
        for c in (6, 9):
            configs += [online(q, c) for q in ("adaptive", "spacefill")] + per_time("ordered", c) + focus_configs(c)
        configs += [online("spacefill", 12)] + per_time("ordered", 12)
        configs += [online(q, 9) for q in ("random", "hybrid", "noncurrent")] + per_time("planned", 9)
    else:
        s = json.loads((HERE / "settings.json").read_text())
        ids, seeds, c, f = range(100, 120), (0, 1), s["centers"], s["focused"]
        configs = [online(q, c) for q in ("random", "spacefill", "adaptive", "noncurrent", "hybrid")]
        configs += per_time("ordered", c) + per_time("planned", c) + per_time("focused", c, "focused chosen", **f)
        configs += per_time("focused", c, "focused first_version")
        o = dict(xy_overhead=.05)           # what changes if every lateral move also costs 50 ms
        configs += [dict(name=q + " +xy", policy=q, centers=c, times=(16.5,), **o) for q in ("spacefill", "adaptive", "ordered")]
        configs += [dict(name="focused chosen +xy", policy="focused", centers=c, times=(16.5,), **o, **f)]
    jobs = [(fam, i, seeds, configs) for i in ids for fam in ("exp", "morse")]
    rows = []
    with Pool(4) as pool:
        for k, r in enumerate(pool.imap_unordered(surface_job, jobs)):
            rows += r
            print(k + 1, "/", len(jobs), r[0]["family"], r[0]["surface"], round(sum(q["wall_s"] for q in r)), "s", flush=True)
            with open(OUT / f"{stage}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print("BENCHMARK DONE", stage)


if __name__ == "__main__":
    main()

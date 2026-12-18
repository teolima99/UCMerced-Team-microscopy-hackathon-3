"""python level_check.py [WORKERS] -> results/level_check.csv, results/level_curve.csv
Do we accept more scenes than the kit only because our error bar is less strict? The kit divides its 5 % over three looks, we use the factor
1.96 at every look. Here both rules get every level of strictness, on the same scenes:
  tuning scenes (seeds from 100000): each rule gets its own best settings by one criterion, written before looking: the error bar holds in at least 95 % of
                                     the accepted scenes, then most accepted scenes, then fewest frames;
  final scenes  (seeds from 200000): used once, with those settings. Neither set was used before in this folder.
The curve shows every level on the final scenes, so that the two rules can be compared at equal measured coverage."""
import csv, itertools, sys
from multiprocessing import Pool
import numpy as np
import scenes, trust
from scenes import scene_list, simulate
from trust import LOOKS, TOL, Geometry, analyse, decide
from fair_gate import KS, VIS, gate, score
from holo_challenge.core import measurement, reconstruct

GEO = Geometry()
scenes.BASE.update(tuning=100000, final=200000)
Z_KIT = 2.394                                        # the kit's level: 5 % divided over three looks, two-sided
ZS = np.round(np.r_[1.2:2.8:0.05, 1.96, Z_KIT], 3)
LEVELS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45)
REPEATS, EXTRA = 300, 1800


def walk(looks, z):
    """Our rule with the factor z instead of 1.96."""
    for n, (value, sd, rep, need, snr, flags) in zip(LOOKS, looks):
        d, _ = decide(dict(half=max(z * sd, rep), snr=snr, need=need * z * z, flags=flags), n)
        if d != "acquire_more": break
    return d == "accept", value, max(z * sd, rep), n


def look(Do, Dr, **kw):
    out = []
    for n in LOOKS:
        trust.Z = 1e6; a = analyse(Do[:n], Dr[:n], GEO, **kw)          # half width = 1e6 sigma
        trust.Z = 1e-3; b = analyse(Do[:n], Dr[:n], GEO, **kw)         # half width = the part from the repeats, if anything moved; need = 1e-6 x need at z = 1
        out.append((a["value"], a["half"] / 1e6, b["half"] if b["flags"] else 0.0, b["need"] * 1e6, a["snr"], a["flags"]))
    trust.Z = 1.96
    return out


def one(job):
    _, _, seed, c, v = job
    o, r, truth = simulate(seed, counts=c, visibility=v)
    k = [reconstruct(a, b) for a, b in zip(o, r)]
    Do, Dr = (np.array([GEO.spectrum(x) for x in s]) for s in (o, r))
    tv = measurement(truth); ours = []
    for L in (look(Do, Dr), look(Do, Dr, noise="poisson", counts=float(np.mean(o)))):
        ours.append([(a, abs(val - tv), h, n) for a, val, h, n in (walk(L, z) for z in ZS)])
    q = None                                                           # the published rule itself, as a check of the shortcut above
    for n in LOOKS:
        q = analyse(Do[:n], Dr[:n], GEO); d, _ = decide(q, n)
        if d != "acquire_more": break
    return [measurement(x.phase) - tv for x in k], [x.visibility for x in k], ours, (d == "accept", abs(q["value"] - tv), q["half"], n)


def full(a, e, h, n):
    s = score(a, e, h, n); m = a.sum()
    return dict(scenes=len(a), **s, bar_holds_se=np.sqrt(s["bar_holds"] * (1 - s["bar_holds"]) / m) if m else np.nan)


if __name__ == "__main__":
    D = {}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p:
        for split in ("tuning", "final"):
            jobs = scene_list(split, REPEATS, EXTRA); x = p.map(one, jobs, chunksize=8)
            O = np.array([i[2] for i in x], float)                     # scene, noise model, z, (accepted, error, half, pairs)
            D[split] = dict(val=np.array([i[0] for i in x]), vis=np.array([i[1] for i in x]), O=O, kit=np.array([j[0] == "kit" for j in jobs]))
            pub = np.array([i[3] for i in x], float)
            assert np.allclose(pub, O[:, 0, list(ZS).index(1.96)], rtol=1e-6), "shortcut differs from trust.py"
    def ours(split, m, z):
        a, e, h, n = D[split]["O"][:, m, list(ZS).index(z)].T
        return a > 0, e, h, n
    def kit(split, s): return gate(D[split]["val"], D[split]["vis"], *s)
    best = lambda g: max((x for x in g if x[1]["bar_holds"] >= 0.95), key=lambda x: (x[1]["accepted"], -x[1]["frames"]))[0]
    z_best = [best([(z, score(*ours("tuning", m, z))) for z in ZS]) for m in (0, 1)]
    s_best = best([(s, score(*kit("tuning", s))) for s in itertools.product(LEVELS, VIS, KS)])
    table = [("kit as given", kit, (0.05, 0.08, np.inf)), ("kit with forecast, at its own level (settings of fair_gate.py)", kit, (0.05, 0.18, 1.5)),
             ("kit with forecast, tuned to 95 % coverage", kit, s_best),
             ("ours as published, 1.96 at every look", lambda s, z: ours(s, 0, z), 1.96), ("ours at the kit's level", lambda s, z: ours(s, 0, z), Z_KIT),
             ("ours, tuned to 95 % coverage", lambda s, z: ours(s, 0, z), z_best[0]),
             ("plain shot noise, 1.96", lambda s, z: ours(s, 1, z), 1.96), ("plain shot noise, tuned to 95 % coverage", lambda s, z: ours(s, 1, z), z_best[1])]
    rows = []
    for name, f, s in table:
        for split in D:
            r = f(split, s); k = D[split]["kit"]
            for part, m in (("all", np.ones(len(k), bool)), ("kit's six conditions", k), ("random dose and contrast", ~k)):
                rows.append(dict(method=name, settings=str(s), scenes_from=split, part=part, **full(*(c[m] for c in r))))
    curve = [dict(method="ours", level=z, **full(*ours("final", 0, z))) for z in sorted(set(ZS))]
    curve += [dict(method="plain shot noise", level=z, **full(*ours("final", 1, z))) for z in sorted(set(ZS))]
    curve += [dict(method="kit with forecast", level=a, **full(*kit("final", (a, *s_best[1:])))) for a in LEVELS]
    for file, R in (("level_check", rows), ("level_curve", curve)):
        with open(f"results/{file}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, R[0].keys()); w.writeheader()
            w.writerows([{k: (f"{v:.4g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in R])
        print(open(f"results/{file}.csv").read())

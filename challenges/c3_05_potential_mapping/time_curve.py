"""Error of the energy map against measuring time, 8 to 300 s, with a finer lateral model when there are more data.

python time_curve.py dev     surfaces 0-4 of each family: fixes the number of lateral functions per axis for every strategy and time
python time_curve.py test    surfaces 200-214 of each family, never used before, with the choice in time_settings.json
python time_curve.py table   tables of both
The points are measured as before (6 functions per axis decide where to go); only the fit of the energy uses 6, 9 or 12.
The candidate points are 1 A apart (21 x 21 x 11) instead of 1.25 A, so that they last for 300 s.
One process, about 350 MB. Rows in outputs/c3_05/time_<stage>.csv.
"""
import csv
import json
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from surfaces import HERE, ROOT, Surface, simulator, write_h5
from policies import LOW_SCHEDULE, run
from reconstruct import EnergyBasis, Posterior, grid

OUT = ROOT / "outputs/c3_05"
TIMES = (8.2, 16.5, 30., 60., 120., 300.)
CENTERS = (6, 9, 12)
HEIGHTS = np.array([0, .3, .7, 1.4, 3, 6])
FOCUSED = dict(schedule=LOW_SCHEDULE, focus=.77, near_weight=0.)
STRATEGIES = dict(spacefill=("spacefill", {}, False, TIMES), adaptive=("adaptive", {}, False, TIMES),   # policy, settings, new run for
                  planned=("planned", {}, True, TIMES[:5]), focused=("focused", FOCUSED, True, TIMES[:4]))  # every time?, times
WT = np.array([1., 4., 1.]) / 6
GOOD = .5                                    # a map is called good when its contrast error is below half that of a flat map


def refit(acq, bounds, md, centers, t):
    """Bayesian fit of the energy, with any number of lateral functions, on the points finished by time t."""
    basis = EnergyBasis(bounds, md["resonance_frequency"], md["oscillation_amplitude"], 1800., centers)
    obs = [o for o in acq.obs if o["valid"] and o["t_s"] <= t + 1e-6]
    loc = np.array([o["locations"] for o in obs])
    X = np.einsum("j,ijk->ik", WT, basis.frequency(loc.reshape(-1, 3)).reshape(len(obs), 3, -1))
    y, s = np.array([o["corrected_df_hz"] for o in obs]), np.array([o["sigma_hz"] for o in obs])
    A = X / s[:, None]
    post = Posterior(basis.n)
    post.C = np.linalg.inv(np.eye(basis.n) + A.T @ A)
    post.mu = post.C @ (A.T @ (y / s))
    return basis, post, len(obs)


def errors(e):
    """RMS error in meV: as it is, and of the lateral contrast (mean of every plane removed)."""
    q = e.reshape(-1, len(HEIGHTS))
    c = q - q.mean(0)
    return dict(rms=1e3 * np.sqrt(np.mean(q ** 2)), contrast=1e3 * np.sqrt(np.mean(c ** 2)), near=1e3 * np.sqrt(np.mean(c[:, 0] ** 2)))


def fast_point(arrays):
    """The simulator's own trilinear interpolation, written for our evenly spaced maps: same values, several times faster."""
    cur, df = arrays["Current"], arrays["FrequencyShift"]

    def point(x, y, z):
        fx, fy, fz = x / .25, y / .25, min(z, 30.) / .1
        i, j, k = min(max(int(fx), 0), 79), min(max(int(fy), 0), 79), min(max(int(fz), 0), 299)
        a, b, c = fx - i, fy - j, fz - k
        n0 = (j * 81 + i) * 301 + k
        w = ((n0, (1 - a) * (1 - b) * (1 - c)), (n0 + 1, (1 - a) * (1 - b) * c), (n0 + 301, a * (1 - b) * (1 - c)), (n0 + 302, a * (1 - b) * c),
             (n0 + 24381, (1 - a) * b * (1 - c)), (n0 + 24382, (1 - a) * b * c), (n0 + 24682, a * b * (1 - c)), (n0 + 24683, a * b * c))
        return dict(Current=sum(q * cur.item(n) for n, q in w), FrequencyShift=sum(q * df.item(n) for n, q in w))
    return point


def acquisitions(sid, fam, names, times=None, seed=0):
    """Yield (strategy, time, acquisition, bounds, metadata) for one surface."""
    surf = Surface(sid, fam)
    with tempfile.TemporaryDirectory() as d:
        arrays = write_h5(Path(d) / "s.h5", surf)
        for name in names:
            policy, kw, per_time, own = STRATEGIES[name]
            for group in ([(t,) for t in times or own] if per_time else [times or own]):
                with simulator(Path(d) / "s.h5", arrays) as sim:
                    sim._reader.point = fast_point(arrays)
                    _, acq = run(sim, policy, T=max(group), seed=1000 * sid + seed, nxy=21, max_targets=10 ** 6, **kw)
                    b, md = sim.get_bounds(), sim.get_metadata()
                for t in group:
                    yield name, t, acq, b, md


def surface_rows(sid, fam, choice=None):
    surf, rows = Surface(sid, fam), []
    p, _ = grid(dict(x=(0, 20), y=(0, 20)), 31, HEIGHTS)
    truth = surf.values(p)
    flat = {f"{k}_{c}": v for c in ("total", "apex") for k, v in errors(truth[c]).items()}
    rows.append(dict(family=fam, surface=sid, strategy="flat", T=0., centers=0, targets=0, **flat, cover_total=np.nan, cover_apex=np.nan))
    for name, t, acq, b, md in acquisitions(sid, fam, STRATEGIES):
        for c in CENTERS if choice is None else (choice[name][str(t)],):
            basis, post, n = refit(acq, b, md, c, t)
            r = {}
            for q in ("total", "apex"):
                m, s = post.predict(basis.energy(p, q))
                e = m - truth[q]
                r.update({f"{k}_{q}": v for k, v in errors(e).items()})
                r["cover_" + q] = float(np.mean(np.abs(e) <= 1.96 * s))
            rows.append(dict(family=fam, surface=sid, strategy=name, T=t, centers=c, targets=n, **r))
    return rows


def load(stage):
    rows = list(csv.DictReader(open(OUT / f"time_{stage}.csv")))
    return [{k: v if k in ("family", "strategy") else float(v) for k, v in r.items()} for r in rows]


def pick(rows, metric, fam=None, **kw):
    """One value per surface, in a fixed order."""
    s = [r for r in rows if fam in (None, r["family"]) and all(r[k] == v for k, v in kw.items())]
    return np.array([r[metric] for r in sorted(s, key=lambda r: (r["family"], r["surface"]))])


def choose():
    """Rule: for every strategy and time, the number of functions with the lowest geometric mean of
    (contrast error of the total energy x contrast error of the apex energy) over the development surfaces."""
    rows = load("dev")
    out = {}
    for s in STRATEGIES:
        out[s] = {}
        for t in STRATEGIES[s][3]:
            cost = [np.mean(np.log(pick(rows, "contrast_total", strategy=s, T=t, centers=c) * pick(rows, "contrast_apex", strategy=s, T=t, centers=c)))
                    for c in CENTERS]
            out[s][str(t)] = CENTERS[int(np.argmin(cost))]
    (HERE / "time_settings.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


def tables():
    for stage in ("dev", "test"):
        if not (OUT / f"time_{stage}.csv").exists():
            continue
        rows = load(stage)
        for fam in (None, "exp", "morse"):
            f = {m: pick(rows, m, fam, strategy="flat") for m in ("contrast_total", "contrast_apex", "rms_total", "rms_apex", "near_total", "near_apex")}
            print(f"\n{stage.upper()} {fam or 'all'}, {len(f['rms_total'])} surfaces, one noise seed. Mean error in meV over surfaces; "
                  f"ratio to evenly spread points at the same time (geometric mean) [95 % interval over surfaces]; share of good maps")
            print("  contrast = mean of every plane removed; near = the same at the closest plane only; rms = as it is")
            print("  flat map / zero: ", "  ".join(f"{m} {v.mean():.1f}" for m, v in f.items()))
            for t in TIMES:
                for s in STRATEGIES:
                    for c in CENTERS:
                        if not len(pick(rows, "targets", fam, strategy=s, T=t, centers=c)):
                            continue
                        g = lambda m: pick(rows, m, fam, strategy=s, T=t, centers=c)
                        line = f"  {t:5} s {s:9s} {c:2d} functions n={g('targets').mean():5.0f}"
                        for m in ("contrast_total", "contrast_apex"):
                            line += f" | {m} {g(m).mean():5.1f}"
                            if stage == "test" and s != "spacefill":
                                q = np.log(g(m) / pick(rows, m, fam, strategy="spacefill", T=t))
                                b = q[np.random.default_rng(0).integers(0, len(q), (4000, len(q)))].mean(1)
                                line += " x{:.2f} [{:.2f}, {:.2f}]".format(*np.exp([q.mean(), *np.percentile(b, [2.5, 97.5])]))
                            line += f" good {np.mean(g(m) < GOOD * f[m]):.0%}, worse than flat {np.mean(g(m) > f[m]):.0%}"
                        line += f" | near {g('near_total').mean():.1f} / {g('near_apex').mean():.1f} | rms {g('rms_total').mean():.1f} / {g('rms_apex').mean():.1f}"
                        print(line + f" | 95 % bars hold the truth {g('cover_total').mean():.0%} / {g('cover_apex').mean():.0%}")


def main():
    stage = sys.argv[1]
    if stage == "table":
        return tables()
    if stage == "choose":
        return choose()
    ids = range(5) if stage == "dev" else range(200, 215)
    if len(sys.argv) > 2:
        ids = range(int(sys.argv[2]))
    choice = None if stage == "dev" else json.loads((HERE / "time_settings.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for i in ids:
        for fam in ("exp", "morse"):
            rows += surface_rows(i, fam, choice)
            print(stage, fam, i, f"{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB", flush=True)
            with open(OUT / f"time_{stage}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    if stage == "dev":
        choose()
    print("DONE", stage)


if __name__ == "__main__":
    main()

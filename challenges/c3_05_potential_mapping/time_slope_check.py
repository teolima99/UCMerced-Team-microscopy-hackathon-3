"""Does the stiffer bulk part (time_slope.py, stiffness 0.1) hold with the full simulator? Nothing is chosen here.

python time_slope_check.py        24 new surfaces (500-511 of each family), then 500-504 of each family again with the slopes and the twist
                                  of the bulk part 2, 4 and 8 times steeper (about 30 minutes, one process)
python time_slope_check.py table  the table of the saved rows
Every surface: 300 s of evenly spread points in TipVoxel with feedback and noise, read at 16.5, 60, 120 and 300 s; old fit, stiffer fit, flat map.

Rule, written before the first run. The claim holds if, for the total energy with the mean of each height removed, at 300 s:
  1. stiffer minus old and stiffer minus flat are both below zero with their whole 95 % interval (surfaces drawn again within each family);
  2. the mean error of the stiffer fit is below half that of the flat map;
  3. at least half of the surfaces have a good map (error below half of flat).
60 s is judged in the same way and reported beside it, and each family is shown alone. Every surface run is in the table.
The stiffer fit stops helping at the first steepness where the interval of stiffer minus old is not wholly below zero.
"""
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

from policies import run
from surfaces import Surface, simulator, write_h5
from time_curve import OUT, fast_point
from time_slope import TIMES, one

MAIN, STEEP, FACTORS = range(500, 512), range(500, 505), (2, 4, 8)
ROWS = OUT / "time_slope_check.pkl"


def measure(surf, seed):
    """300 s of evenly spread points in the simulator; only what an operator would have."""
    with tempfile.TemporaryDirectory() as d:
        arrays = write_h5(Path(d) / "s.h5", surf)
        with simulator(Path(d) / "s.h5", arrays) as sim:
            sim._reader.point = fast_point(arrays)
            _, acq = run(sim, "spacefill", T=300., seed=seed, nxy=21, max_targets=10 ** 6)
            b, md = sim.get_bounds(), sim.get_metadata()
    o = [q for q in acq.obs if q["valid"]]
    return dict(loc=np.array([q["locations"] for q in o]), y=np.array([q["corrected_df_hz"] for q in o]), s=np.array([q["sigma_hz"] for q in o]),
                t=np.array([q["t_s"] for q in o]), f0=md["resonance_frequency"], A=md["oscillation_amplitude"], b=np.array([b[c] for c in "xyz"]))


def interval(v, fam):
    rng = np.random.default_rng(0)
    groups = [v[fam == f] for f in np.unique(fam)]
    b = np.concatenate([g[rng.integers(0, len(g), (10000, len(g)))] for g in groups], 1).mean(1)
    return f"{v.mean():5.1f} [{np.percentile(b, 2.5):5.1f}, {np.percentile(b, 97.5):5.1f}]"


def table(rows):
    for steep in (1,) + FACTORS:
        for label, sids, fams in (("all", MAIN, ("exp", "morse")), ("exp", MAIN, ("exp",)), ("morse", MAIN, ("morse",)), ("only 500-504", STEEP, ("exp", "morse"))):
            keys = [k for k in rows if k[0] == steep and k[1] in fams and k[2] in sids]
            if label == "only 500-504" and steep > 1:
                continue
            fam, R = np.array([k[1] for k in keys]), [rows[k] for k in keys]
            flat = np.array([r["flat"][0] for r in R])
            print(f"\nslopes x{steep}, {label}, {len(R)} surfaces. Total energy, mean of each height removed, meV, 95 % interval. Flat map {interval(flat, fam)}")
            for t, _ in TIMES:
                old, new, ev = (np.array([r[t, s] for r in R]) for s in (1., .1, "by evidence"))
                print(f"  {t:5} s old {interval(old[:, 0], fam)} good {np.sum(old[:, 0] < flat / 2):2d} | stiffer {interval(new[:, 0], fam)} good {np.sum(new[:, 0] < flat / 2):2d}"
                      f" | stiffer-old {interval(new[:, 0] - old[:, 0], fam)} better on {np.sum(new[:, 0] < old[:, 0]):2d} | stiffer-flat {interval(new[:, 0] - flat, fam)}"
                      f" | by evidence {ev[:, 0].mean():4.1f} good {np.sum(ev[:, 0] < flat / 2):2d} | level included {new[:, 3].mean():5.1f} | in the bars {old[:, 4].mean():.0%} {new[:, 4].mean():.0%}"
                      f" | plane removed {old[:, 2].mean():4.1f} {new[:, 2].mean():4.1f} | apex {old[:, 1].mean():4.1f} {new[:, 1].mean():4.1f}")
    print("\nEvery surface at 300 s: steepness, family, number, flat, old, stiffer")
    for k, r in rows.items():
        print(" ", *k, *(f"{v:5.1f}" for v in (r["flat"][0], r[300., 1.][0], r[300., .1][0])))


def main():
    rows = {}
    for steep, sids in [(1, MAIN)] + [(f, STEEP) for f in FACTORS]:
        for sid in sids:
            for fam in ("exp", "morse"):
                surf = Surface(sid, fam)
                surf.tilt = surf.tilt * steep
                d = measure(surf, 1000 * sid)
                if steep == 1:
                    np.savez(OUT / f"check_{fam}_{sid}.npz", **d)
                rows[steep, fam, sid] = one(surf, d, d["y"])
                ROWS.write_bytes(pickle.dumps(rows))
                r = rows[steep, fam, sid]
                print(steep, fam, sid, len(d["y"]), *(f"{v:.1f}" for v in (r["flat"][0], r[300., 1.][0], r[300., .1][0])), flush=True)


if __name__ == "__main__":
    table(pickle.loads(ROWS.read_bytes())) if "table" in sys.argv else main()

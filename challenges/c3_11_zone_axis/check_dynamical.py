"""Does the orientation loop survive real (dynamical) patterns? In every run the twin answered with its two-beam model, because
its multislice refuses the window that our beam needs. Here its multislice is called directly with a larger window: for some
particles the loop pattern -> orientation -> tilt is run with two-beam and with multislice patterns, without images, stage drift
or search. Writes check_dynamical.csv. About 1 min per multislice pattern.
    EDMORE=... PYTHONPATH=KIT python check_dynamical.py [PARTICLES PER SPECIMEN] [SPECIMEN ...]"""
import csv
import math
import sys
import time

import numpy as np

from mlm3 import zone_axis as za
from tem_twin3.multiscale.engine import Engine

import orient
import solution

N, FIELD, R_BEAM, DISC = 1024, 85.0, 18.0, 8.3        # pixels, mrad across, nm, px: as in the runs
LAM = solution.wavelength_m(300e3) * 1e9
optics = dict(ht_kv=300, tau_mrad=(0.0, 0.0))
yy, xx = np.indices((N, N)) - (N - 1) / 2
psf = (np.hypot(xx, yy) <= DISC).astype(float)
psf /= psf.sum()
rng = np.random.default_rng(5)
count = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rows = []


def loop(eng, q, spec, cr, dynamical):
    """The decisions of solution.to_zone_axis on simulated patterns. Returns (true angle to the zone, patterns, matches)."""
    size = q["size_nm"].get("a") or q["size_nm"]["d"]
    tr = (spec["thick"][0] * size, spec["thick"][1] * size)
    cover = min(1.0, 0.8 * size ** 2 / 784)
    only = solution.FLAT[0] if spec.get("lies") is solution.FLAT else None
    ab, ps, fit, match = np.zeros(2), [], None, []
    for it in range(8):
        f = eng.diffraction_dynamical if dynamical else eng.diffraction
        d = f(optics, (q["x_nm"], q["y_nm"]), R_BEAM, N, FIELD, tuple(ab), psf=psf, **(dict(max_window_px=4096) if dynamical else {}))
        P = np.clip(d["pattern"], 0, None)
        P = rng.poisson(P / P.max() * 0.35 * 2500 * 18 * 16) / 16.0   # noise of the camera as exposed in a run
        ps.append(orient.Spots(P, FIELD / N, LAM, ab, cover, (np.array([511.5, 511.5]), DISC)))
        fit = orient.next_fit(cr, ps, tr, spec["shape"], fit, spec.get("lies"))
        a, b, uvw, ang = orient.nearest_zone(cr, fit["R"], ab, only)
        match.append(round(fit["scores"][-1], 2))
        if fit["sure"] and ang < 0.8:
            break
        step = (np.array([a, b]) if fit["sure"] or it % 2 else ab + [1.5, 1.5]) - ab
        ab = ab + step * min(1.0, 7.0 / max(np.abs(step).max(), 1e-9))
    mis, zone = za.zone_misorientation(np.array(q["orientation_matrix"]), za.ms.material(q["material"]).structure, *ab)
    return mis, zone, len(ps), match, ang


for sample in sys.argv[2:] or ["MgO_small_cubes", "Au_on_holey_carbon"]:
    spec = solution.SPECIMENS[sample]
    sp = za.ms.build(sample)
    eng = Engine(sp)
    cr = orient.Crystal(spec["crystal"], LAM, spec.get("shell"))
    ps = sp.truth(-1500, -1500, 1500, 1500)["particles"]
    xy = np.array([[q["x_nm"], q["y_nm"]] for q in ps])
    alone = [q for q in ps if np.sort(np.hypot(*(xy - [q["x_nm"], q["y_nm"]]).T))[1] > 45 and 9 <= (q["size_nm"].get("a") or q["size_nm"]["d"]) <= 20]
    for q in [alone[i] for i in rng.permutation(len(alone))[:count]]:
        for dyn in (False, True):
            t = time.time()
            mis, zone, n, match, ang = loop(eng, q, spec, cr, dyn)
            rows.append(dict(specimen=sample, size_nm=round(q["size_nm"].get("a") or q["size_nm"]["d"], 1), patterns_from="multislice" if dyn else "two-beam",
                             true_angle_mrad=round(mis, 2), angle_believed_mrad=round(ang, 2), zone="%d %d %d" % tuple(zone), patterns=n,
                             match=" ".join(map(str, match)), seconds=round(time.time() - t)))
            print(rows[-1], flush=True)
            with open("check_dynamical.csv", "w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(rows)

"""Would an answer that never looks at the specimen pass? Same seeds and check as the final scoring.

- raster_count: always 227 (mean of practice seeds 1-3).
- find_particles: (a) the true particles of a practice seed with the same request, at the same places relative to the start;
  (b) the true map of the specimen, which is the same for every seed, at the stage coordinates of the microscope.
- center_c2_aperture: the mean true centre of practice seeds 1-13.
- tem_autofocus, eucentric_height: do nothing.
Uses the ground truth on purpose; nothing of this is in skills/.

    python fixed_answers.py --first-seed 401 --seeds 12"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("MLM3_CHALLENGES", HERE.parents[2] / "ext" / "MLM3_Challenges"))))
from mlm3 import skills as S  # noqa: E402
from autoscript_tem_microscope_client.structures import Point  # noqa: E402


def wanted(par, x, y, half=3000.0):
    ps = S._particles("MgO_Au_ZnO_powder", x - half, y - half, x + half, y + half)
    return np.array([[p["x_nm"], p["y_nm"]] for p in ps if par["size_nm"][0] <= p["equivalent_diameter_nm"] <= par["size_nm"][1]
                     and par["aspect"][0] <= S._aspect(p) <= par["aspect"][1]])


def true_centre(m, step=4e-6, unit=20e-6):
    """Where the aperture's centre is, from the truth metric at three positions (1 unit = 20 um)."""
    c2 = m.optics.aperture_mechanisms.C2
    p = c2.position
    r = []
    for dx, dy in ((0, 0), (step, 0), (0, step)):
        c2.position = Point(p.x + dx, p.y + dy)
        r.append(S.metrics(m)["c2Aperture"] * unit)
    c2.position = p
    return np.array([p.x + (r[0] ** 2 - r[1] ** 2 + step ** 2) / (2 * step), p.y + (r[0] ** 2 - r[2] ** 2 + step ** 2) / (2 * step)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-seed", type=int, default=401)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args()
    m = S.connect(a.port)
    mean_c2 = []
    for s in range(1, 14):
        S.prepare(m, "center_c2_aperture", s)
        mean_c2.append(true_centre(m))
    mean_c2 = np.mean(mean_c2, axis=0)
    stored = {}
    for s in range(1, 14):
        par, tru = S.prepare(m, "find_particles", s)
        c, o = np.array(tru["centre_nm"]), np.array(tru["offset_nm"])
        stored.setdefault(json.dumps(par), wanted(par, *(c + o)) - (c + o))
    res = {k: [] for k in ("raster_count", "find_particles (a)", "find_particles (b)", "center_c2_aperture", "tem_autofocus",
                           "eucentric_height")}
    for s in range(a.first_seed, a.first_seed + a.seeds):
        for task in S.TASKS:
            par, tru = S.prepare(m, task, s)
            tries = {task: {}}
            if task == "raster_count":
                tries = {task: {"count": 227}}
            elif task == "find_particles":
                c = np.array(tru["centre_nm"])
                tries = {"find_particles (a)": {"positions_nm": (stored.get(json.dumps(par), np.zeros((0, 2))) + c).tolist()},
                         "find_particles (b)": {"positions_nm": wanted(par, *c).tolist()}}
            elif task == "center_c2_aperture":
                m.optics.aperture_mechanisms.C2.position = Point(*mean_c2)
            for name, out in tries.items():
                ok, det = S.check(m, task, par, tru, out)
                res[name].append(dict(seed=s, ok=bool(ok), **det))
    for k, v in res.items():
        print("%-22s %d/%d" % (k, sum(r["ok"] for r in v), len(v)))
    (HERE / "log" / ("fixed_answers_%d_%d.json" % (a.first_seed, a.seeds))).write_text(json.dumps(res, indent=1, default=float))

"""Attempts to break center_c2_aperture, find_particles and raster_count: conditions that neither the kit's start nor the development
had. The kit's own start and check are used; only the condition named in each line differs.

    python stress_new_skills.py c2 --seeds 21 22 23
    python stress_new_skills.py particles --seeds 21 22 23
    python stress_new_skills.py count --seeds 21 22 23
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("MLM3_CHALLENGES", HERE.parents[2] / "ext" / "MLM3_Challenges"))))
from mlm3 import skills as S  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, StagePosition  # noqa: E402

C2 = {  # condition: hidden errors of the column (the kit: lens axis 0.5 um off, level "slight")
    "lens on axis": {"level": "slight", "mis": {"ap": 1.0, "cax": 0.0}},
    "lens 2 um off axis": {"level": "slight", "mis": {"ap": 1.0, "cax": 2.0}},
    "lens 5 um off axis": {"level": "slight", "mis": {"ap": 1.0, "cax": 5.0}},
    "earlier kit's fixed sweep, 2000 nm": {"ishift": 2000},
    "beam tilt error 3x": {"level": "slight", "mis": {"ap": 1.0, "tau": 0.3}},
    "level realistic": {"level": "realistic", "mis": {"ap": 1.0}}}
OTHER = {"type": "powder", "seed": 4711, "name": "other powder", "support": {"kind": "lacey", "thickness_nm": 30},
         "number_per_um2": 25, "fraction_basis": "number",
         "phases": [{"material": "Au", "fraction": 0.3, "shape": "cube", "size_nm": 28, "orientation": "facet"},
                    {"material": "MgO", "fraction": 0.4, "shape": "sphere", "size_nm": 35},
                    {"material": "ZnO", "fraction": 0.3, "shape": "rod", "size_nm": 12, "aspect": 8}]}
PARTICLES = {"new area 35 um away": (30e-6, -20e-6, None), "new area 40 um away": (-25e-6, 30e-6, None),
             "other powder, holey carbon": (0.0, 0.0, dict(OTHER, support={"kind": "holey", "thickness_nm": 20})),
             "other powder, lacey carbon": (0.0, 0.0, OTHER)}


def gold(**kw):
    """The kit's gold on holey carbon (8 nm, 60 per um2, film and particle pattern 1) with something changed."""
    part = {"material": "Au", "shape": "sphere", "size_nm": {"d": kw.get("d", 8)}, "size_cv": 0.3,
            "number_per_um2": kw.get("density", 60), "orientation": "random"}
    return {"type": "particles_on_support", "seed": kw.get("seed", 1), "name": "other gold", "particles": [part],
            "support": {"kind": kw.get("film", "holey"), "thickness_nm": 20}}


COUNT = {"new area 35 um away": (30e-6, -20e-6, None), "new area 40 um away": (-25e-6, 30e-6, None),
         "another grid of the same kind": (0.0, 0.0, gold(seed=77)), "half as many particles": (0.0, 0.0, gold(seed=78, density=30)),
         "twice as many particles": (0.0, 0.0, gold(seed=79, density=120)), "5 nm particles": (0.0, 0.0, gold(seed=80, d=5)),
         "lacey carbon": (0.0, 0.0, gold(seed=81, film="lacey"))}


def column(m, cond):
    S._cfg(m).get_value("twin.state=" + json.dumps(cond))
    f, mt = m.optics.focusing.tem, S.metrics(m)                        # as the kit: objective on the eucentric plane
    f.defocus = f.defocus + (mt["eucentricZ_um"] * 1e3 - mt["defocus_nm"]) * 1e-9
    f.reset_defocus()


def elsewhere(m, truth, dx, dy, other):
    if other:
        S._cfg(m).get_value("twin.msample=" + json.dumps(other))
    if dx or dy:
        p = m.specimen.stage.position
        m.specimen.stage.absolute_move(StagePosition(x=p.x + dx, y=p.y + dy))
        S._cfg(m).get_value("twin.state=" + json.dumps({"calStage": {"x": 0.0, "y": 0.0}}))
    p = m.specimen.stage.position
    truth.update(centre_nm=(p.x * 1e9, p.y * 1e9), offset_nm=S._frame_offset(m))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["c2", "particles", "count"])
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--seeds", type=int, nargs="*", default=[21, 22, 23])
    ap.add_argument("--folder", default=str(HERE.parent / "skills"))
    a = ap.parse_args()
    m = S.connect(a.port)
    task = {"c2": "center_c2_aperture", "particles": "find_particles", "count": "raster_count"}[a.what]
    mod = S.load_skills(a.folder)[task]
    powder, res = S._particles, []
    for name, cond in {"c2": C2, "particles": PARTICLES, "count": COUNT}[a.what].items():
        for seed in a.seeds:
            params, truth = S.prepare(m, task, seed)
            if a.what == "c2":
                column(m, cond)
                truth["start"] = S.metrics(m)["c2Aperture"]
            else:
                elsewhere(m, truth, *cond)
                if a.what == "count":                                  # the region moves with the start point
                    x, y = cond[0] * 1e9, cond[1] * 1e9
                    params["region_nm"] = [v + d for v, d in zip(params["region_nm"], (x, y, x, y))]
                S._particles = (lambda s, *r: powder(cond[2], *r)) if cond[2] else powder
            t0 = time.time()
            try:
                out, err = mod.run(m, **params), None
            except Exception as ex:
                out, err = {}, repr(ex)
            ok, det = S.check(m, task, params, truth, out)
            res.append(dict(condition=name, seed=seed, ok=bool(ok), seconds=round(time.time() - t0, 1), error=err, params=params,
                            **det, returned={k: v for k, v in (out or {}).items() if k != "positions_nm"}))
            print({k: v for k, v in res[-1].items() if k != "returned"}, flush=True)
    for name in dict.fromkeys(r["condition"] for r in res):
        print("%-40s %d/%d" % (name, sum(r["ok"] for r in res if r["condition"] == name), len(a.seeds)))
    tag = "" if Path(a.folder).name == "skills" else "_" + Path(a.folder).name
    (HERE / "log" / ("stress_%s%s.json" % (a.what, tag))).write_text(json.dumps(res, indent=1, default=float))

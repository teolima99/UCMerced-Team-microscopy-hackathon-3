"""Stress test: the same skills, unchanged, on a specimen that no development turn used (MgO / Au / ZnO powder
instead of Au on holey carbon), with new seeds. Same starts and pass limits as the kit; only the specimen differs.

    python stress_specimen.py --port 7524
"""
import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("MLM3_CHALLENGES", Path(__file__).resolve().parents[3] / "ext" / "MLM3_Challenges"))))   # the organisers' kit
from mlm3 import skills as S  # noqa: E402

SAMPLE = "MgO_Au_ZnO_powder"


# the kit's own start and check, with only the specimen replaced
_base, _particles = S._base, S._particles
S._base = lambda m, sample, *a, **k: _base(m, SAMPLE, *a, **k)
S._particles = lambda sample, *region: _particles(SAMPLE, *region)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--seeds", type=int, nargs="*", default=[201, 202, 203])
    a = ap.parse_args()
    m = S.connect(a.port)
    skills = S.load_skills(HERE.parent / "skills")
    res = {}
    for task in ("tem_autofocus", "eucentric_height", "center_c2_aperture", "raster_count"):
        runs = []
        for seed in a.seeds:
            params, truth = S.prepare(m, task, seed)
            t0 = time.time()
            try:
                out, err = skills[task].run(m, **params), None
            except Exception as ex:
                out, err = {}, repr(ex)
            ok, det = S.check(m, task, params, truth, out)
            runs.append(dict(seed=seed, ok=bool(ok), seconds=round(time.time() - t0, 1), error=err, **det))
            print(task, runs[-1], flush=True)
        res[task] = {"pass_rate": float(np.mean([r["ok"] for r in runs])), "runs": runs}
    (HERE / "log" / "stress_specimen.json").write_text(json.dumps(res, indent=1, default=float))

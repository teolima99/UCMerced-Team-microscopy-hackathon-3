"""Why did our plain alignment of the C2 aperture stop 0.27 um from the true centre? (practice seeds only, uses the truth)

The beam position is compared at two settings of the C2 lens, below and above crossover. A magnetic lens has hysteresis: the beam
lands a few nanometres apart when the same setting is reached from below or from above. Four ways of doing the same alignment:

  mixed       the old order: the low setting is reached from above, the high one from below
  opposite    the low setting from below, the high one from above; if hysteresis is the cause, the error changes sign
  same side   both settings reached from below (the corrected reference)
  mixed, hysteresis off       the old order on a twin whose hysteresis is set to zero

    python hysteresis_check.py --seeds 1 2 3 4"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("MLM3_CHALLENGES", HERE.parents[2] / "ext" / "MLM3_Challenges"))))
from mlm3 import skills as S  # noqa: E402
from fixed_answers import true_centre  # noqa: E402

spec = importlib.util.spec_from_file_location("sweep_null", HERE.parent / "reference" / "center_c2_aperture.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

WAYS = [("mixed", "mixed", None), ("opposite", "opposite", None), ("same side", "same side", None),
        ("mixed, hysteresis off", "mixed", 0.0)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args()
    m = S.connect(a.port)
    rows = []
    for name, approach, hyst in WAYS:
        for s in a.seeds:
            level = dict(S.START_LEVEL["center_c2_aperture"])
            if hyst is not None:
                S.START_LEVEL["center_c2_aperture"] = {**level, "hyst": hyst}
            S.prepare(m, "center_c2_aperture", s)
            S.START_LEVEL["center_c2_aperture"] = level
            log = ref.run(m, approach=approach)
            end = S.metrics(m)["c2Aperture"]
            p = m.optics.aperture_mechanisms.C2.position
            e = (np.array([p.x, p.y]) - true_centre(m)) * 1e6
            rows.append({"way": name, "seed": s, "end": end, "error_um": e.tolist(), "delta": log["delta"], "residual_px": log["residual_px"][-1]})
            print("%-24s seed %d  end %.4f (limit 0.01)  error %+.3f %+.3f um  delta %.4f  residual %.3f px" % (
                name, s, end, *e, log["delta"], log["residual_px"][-1]), flush=True)
    (HERE / "log" / "hysteresis_check.json").write_text(json.dumps(rows, indent=1, default=float))

"""Can any skill pass find_particles? Upper bound from the ground truth: a perfect detector that knows every particle
of the frame but, like a skill, has only the stage read-back to turn image positions into specimen coordinates.

After the kit's prepare: one frame, the centre that the twin really rendered (twin.mtruth), the stage read-back. The
true positions are shifted by (read-back - rendered centre) and given to the kit's own check."""
import json
import os
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]                      # this challenge folder
sys.path.insert(0, os.environ.get("MLM3_CHALLENGES", str(_ROOT.parents[1] / "ext" / "MLM3_Challenges")))
sys.path.insert(0, str(_ROOT / "skills"))
from mlm3 import skills as S  # noqa: E402
import _common as C  # noqa: E402

m = S.connect(int(os.environ.get("TWIN_PORT", "7524")))
passed = 0
for seed in range(1, 9):
    par, tru = S.prepare(m, "find_particles", seed)
    C.grab(m, 512, 0.2)
    cx, cy = json.loads(S._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
    p = m.specimen.stage.position
    ox, oy = p.x * 1e9 - cx, p.y * 1e9 - cy
    gx, gy = tru.get("offset_nm", (0.0, 0.0))                     # newer kits grade in the frame of the skill
    x0, y0 = tru["centre_nm"][0] + gx, tru["centre_nm"][1] + gy
    ps = [q for q in S._particles("MgO_Au_ZnO_powder", x0 - 3000, y0 - 3000, x0 + 3000, y0 + 3000)
          if par["size_nm"][0] <= q["equivalent_diameter_nm"] <= par["size_nm"][1]
          and par["aspect"][0] <= S._aspect(q) <= par["aspect"][1]]
    exact = S.check(m, "find_particles", par, tru, {"positions_nm": [(q["x_nm"] - gx, q["y_nm"] - gy) for q in ps]})[1]["f1"]
    ok, det = S.check(m, "find_particles", par, tru, {"positions_nm": [(q["x_nm"] + ox, q["y_nm"] + oy) for q in ps]})
    passed += ok
    print("seed %d size %s aspect %s  offset (%.0f, %.0f) nm  particles %d  F1 exact stage %.2f  F1 read-back %.2f  %s"
          % (seed, par["size_nm"], par["aspect"], ox, oy, det["true"], exact, det["f1"], "ok" if ok else "FAIL"), flush=True)
print("perfect detector with the stage read-back: %d/8 pass" % passed)

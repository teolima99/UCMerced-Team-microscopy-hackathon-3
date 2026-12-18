import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]                      # this challenge folder
_KIT = os.environ.get("MLM3_CHALLENGES", str(_ROOT.parents[1] / "ext" / "MLM3_Challenges"))
_EDMORE = os.environ.get("EDMORE", str(_ROOT.parents[1] / "ext" / "EDMORE"))
_PORT = int(os.environ.get("TWIN_PORT", "7524"))
import sys, json, time, math, numpy as np
sys.path.insert(0, _KIT)
sys.path.insert(0, str(_ROOT / "skills"))
from mlm3 import skills as S
import _common as C
from autoscript_tem_microscope_client.structures import StagePosition, Point
m = S.connect(_PORT)
p, t = S.prepare(m, "eucentric_height", 1)
print("start", S.metrics(m)["eucentricZ_um"], S.metrics(m)["defocus_nm"], "focus", m.optics.focusing.tem.defocus, "z", m.specimen.stage.position.z)
m.optics.focusing.tem.defocus = 0.0
print("I", C.spread_beam(m), "lit", C.fully_lit(C.grab(m,128,0.1)[0]))
z0 = m.specimen.stage.position.z; e0 = S.metrics(m)["eucentricZ_um"]
mags = list(m.optics.magnification.available_values)
for mag in (98000, 20000):
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    C.spread_beam(m)
    for err in (45, 30, 15, 5, 2, 0.5, 0, -0.5, -2, -5, -15, -45):
        m.specimen.stage.absolute_move(StagePosition(z=z0 + (err - e0)*1e-6))
        t0 = time.time()
        sx, qx = C.tilt_shift_nm(m, 2e-3, axis=0); sy, qy = C.tilt_shift_nm(m, 2e-3, axis=1)
        c = C.contrast(m)
        print("mag %d err %6.1f true %.2f df %.0f | tiltx shift nm %s q %.1f | tilty %s q %.1f | contrast %.4f | %.1fs" % (mag, err, S.metrics(m)["eucentricZ_um"], S.metrics(m)["defocus_nm"], np.round(sx,1), qx, np.round(sy,1), qy, c, time.time()-t0))
m.specimen.stage.absolute_move(StagePosition(z=z0))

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
import center_c2_aperture as K
from autoscript_tem_microscope_client.structures import StagePosition, Point
m = S.connect(_PORT)
c2 = m.optics.aperture_mechanisms.C2
U = 20e-6
def dist(): return S.metrics(m)["c2Aperture"]
def true_centre():
    p0 = c2.position; d0 = dist(); a = 0.5
    c2.position = Point(p0.x + a*U, p0.y); d1 = dist()
    c2.position = Point(p0.x, p0.y + a*U); d2 = dist()
    c2.position = p0
    ex = (d0**2 - d1**2 + a*a)/(2*a); ey = (d0**2 - d2**2 + a*a)/(2*a)   # offset of centre from p0 in units
    return Point(p0.x + ex*U, p0.y + ey*U)
for seed in (1, 2, 3):
    S.prepare(m, "center_c2_aperture", seed)
    pc = true_centre(); c2.position = pc; print("seed", seed, "dist at true centre", dist())
    t0 = time.time(); C.set_mag(m, 8300); i0 = K._crossover(m, 0.30, 0.66, 0.03); K._centre_spot(m, i0); C.set_mag(m, 20000); K._centre_spot(m, i0)
    px = C.grab(m, 512, 0.05)[1]; print("   t", time.time() - t0, "i0", i0, flush=True)
    for delta in (0.05, 0.03):
        try:
            w, d = K._sweep(m, i0, delta); print("  delta", d, "sweep nm/unit", np.round(w*px, 1), "px", round(px, 2), flush=True)
        except Exception as e: print("  fail", e)
    print("  eucentric", S.metrics(m)["eucentricZ_um"], "defocus", m.optics.focusing.tem.defocus)

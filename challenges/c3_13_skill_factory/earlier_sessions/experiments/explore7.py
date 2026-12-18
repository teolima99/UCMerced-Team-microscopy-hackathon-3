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
def beam(n=256, e=0.05):
    a, px = C.grab(m, n, e)
    peak = np.percentile(a, 99.8)
    if peak < 10: return None
    mask = a > 0.3*peak
    ys, xs = np.nonzero(mask)
    edge = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    return dict(c=np.array([(xs.mean()+0.5)/(n/2)-1, (ys.mean()+0.5)/(n/2)-1]), r=math.sqrt(len(xs)/math.pi)/(n/2), edge=bool(edge), peak=peak)
for seed in (1, 2):
    p, t = S.prepare(m, "center_c2_aperture", seed)
    print("seed", seed, t, "I", m.optics.intensity, {k: round(S.metrics(m)[k], 3) for k in ("beamShift", "c2Aperture", "c2Stig", "gunTilt", "eucentricZ_um")})
    C.set_mag(m, 8300)
    Is = np.arange(0.30, 0.66, 0.02); rs = []
    for i in Is:
        m.optics.intensity = float(i); b = beam(); rs.append(b)
        print("  I %.2f" % i, None if b is None else (np.round(b["c"], 3), round(b["r"], 3), b["edge"], round(b["peak"])))

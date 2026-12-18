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
    n = a.shape[0]
    peak = np.percentile(a, 99.8)
    if peak < 10: return None
    mask = a > 0.3*peak
    ys, xs = np.nonzero(mask)
    edge = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    return dict(c=np.array([(xs.mean()+0.5)/(n/2)-1, (ys.mean()+0.5)/(n/2)-1]), r=math.sqrt(len(xs)/math.pi)/(n/2), edge=bool(edge), peak=peak, shape=a.shape, px=px)
p, t = S.prepare(m, "center_c2_aperture", 1)
for mag in (20000, 8300):
    C.set_mag(m, mag)
    for i in (0.40, 0.44, 0.47, 0.50, 0.54):
        m.optics.intensity = float(i); b = beam()
        print(mag, "I %.2f" % i, np.round(b["c"], 3), round(b["r"], 3), b["edge"], b["shape"], round(b["px"], 2))
c2 = m.optics.aperture_mechanisms.C2; p0 = c2.position
def slope():
    m.optics.intensity = 0.42; a = beam(); m.optics.intensity = 0.52; b = beam()
    return b["c"] - a["c"]
s0 = slope(); print("slope0", s0, S.metrics(m)["c2Aperture"])
J = []
for dx, dy in ((4e-6, 0), (0, 4e-6)):
    c2.position = Point(p0.x+dx, p0.y+dy); s = slope(); J.append((s - s0)/4e-6); print("move", dx, dy, s, S.metrics(m)["c2Aperture"])
J = np.column_stack(J); print("J", J)
d = np.linalg.solve(J, s0); print("step", d)
c2.position = Point(p0.x - d[0], p0.y - d[1]); print("after newton", slope(), S.metrics(m)["c2Aperture"])

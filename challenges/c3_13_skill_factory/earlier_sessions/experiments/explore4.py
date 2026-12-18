import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]                      # this challenge folder
_KIT = os.environ.get("MLM3_CHALLENGES", str(_ROOT.parents[1] / "ext" / "MLM3_Challenges"))
_EDMORE = os.environ.get("EDMORE", str(_ROOT.parents[1] / "ext" / "EDMORE"))
_PORT = int(os.environ.get("TWIN_PORT", "7524"))
import sys, json, time, math, numpy as np
sys.path.insert(0, _KIT)
from mlm3 import skills as S
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition, Point
m = S.connect(_PORT)
def img(n=256, e=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x*1e9
def beam(a):
    peak = np.percentile(a, 99.9)
    if peak < 20: return None
    ys, xs = np.nonzero(a > 0.25*peak); n = a.shape[0]
    u = (xs+0.5)/(n/2)-1; v = (ys+0.5)/(n/2)-1
    return dict(frac=len(xs)/a.size, cu=u.mean(), cv=v.mean(), su=u.std(), sv=v.std(), peak=peak)
p, t = S.prepare(m, "center_c2_aperture", 1)
i0 = m.optics.intensity
t0=time.time(); a, px = img(); print("dt256", time.time()-t0, "px", px)
for i in np.arange(0.30, 0.66, 0.025):
    m.optics.intensity = float(i); a, px = img(); b = beam(a)
    print("I %.3f" % i, None if b is None else {k: round(float(v), 3) for k, v in b.items()}, "walk", S.metrics(m)["intensityWalk_nm"])
m.optics.intensity = i0
d = m.optics.deflectors
print("beam_shift", d.beam_shift); b0 = beam(img()[0])
for dx, dy in ((2e-7, 0), (0, 2e-7)):
    d.beam_shift = Point(dx, dy); b = beam(img()[0]); print("bs", dx, dy, b["cu"]-b0["cu"], b["cv"]-b0["cv"])
d.beam_shift = Point(0, 0)
c2 = m.optics.aperture_mechanisms.C2; p0 = c2.position
m.optics.intensity = 0.55; b0 = beam(img()[0]); print("at .55", b0)
for dx, dy in ((2e-6, 0), (0, 2e-6)):
    c2.position = Point(p0.x+dx, p0.y+dy); b = beam(img()[0]); print("c2 move", dx, dy, b["cu"]-b0["cu"], b["cv"]-b0["cv"], S.metrics(m)["c2Aperture"])
c2.position = p0
print(json.dumps({k: S.metrics(m)[k] for k in ("beamShift","c2Aperture","c2Stig","gunTilt","gunShift")}))

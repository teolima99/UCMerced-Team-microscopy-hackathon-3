import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]                      # this challenge folder
_KIT = os.environ.get("MLM3_CHALLENGES", str(_ROOT.parents[1] / "ext" / "MLM3_Challenges"))
_EDMORE = os.environ.get("EDMORE", str(_ROOT.parents[1] / "ext" / "EDMORE"))
_PORT = int(os.environ.get("TWIN_PORT", "7524"))
import sys, json, time, math, numpy as np, importlib.util, pickle
sys.path.insert(0, _KIT)
SK = str(_ROOT / "skills")
sys.path.insert(0, SK)
from mlm3 import skills as S
import _common as C
import eucentric_height as E
from autoscript_tem_microscope_client.structures import StagePosition, Point
m = S.connect(_PORT)
out = {}
for task, sample in (("raster_count", "Au_on_holey_carbon"), ("find_particles", "MgO_Au_ZnO_powder")):
    p, t = S.prepare(m, task, 1)
    t0 = time.time(); r = E.run(m); print(task, "eucentric", time.time() - t0, S.metrics(m)["eucentricZ_um"], S.metrics(m)["defocus_nm"], flush=True)
    if task == "raster_count":
        x0, y0, x1, y1 = p["region_nm"]; cx, cy = (x0+x1)/2, (y0+y1)/2
        m.specimen.stage.absolute_move(StagePosition(x=cx*1e-9, y=cy*1e-9))
    pos = m.specimen.stage.position; cx, cy = pos.x*1e9, pos.y*1e9
    ps = S._particles(sample, cx-3200, cy-3200, cx+3200, cy+3200)
    out[task] = dict(params=p, centre=(cx, cy), particles=[{k: q[k] for k in ("population", "shape", "x_nm", "y_nm", "size_nm", "equivalent_diameter_nm")} for q in ps], images=[])
    for mag, n, df in ((36000, 2048, 0.0), (36000, 2048, -3e-6), (20000, 2048, -3e-6), (20000, 1024, -3e-6), (20000, 2048, -10e-6)):
        C.set_mag(m, mag); m.optics.focusing.tem.defocus = df; C.spread_beam(m); e = C.exposure_for(m, 3000)
        t0 = time.time(); a, px = C.grab(m, n, e); dt = time.time() - t0
        print(task, mag, n, df, "px", px, "dt", dt, "exp", e, "mean", a.mean(), "std", a.std(), flush=True)
        out[task]["images"].append(dict(mag=mag, n=n, df=df, px=px, dt=dt, img=a.astype(np.float32)))
    # stage-move calibration pair at 20000/1024
    C.set_mag(m, 20000); a0, px = C.grab(m, 1024, e)
    m.specimen.stage.absolute_move(StagePosition(x=(cx+300)*1e-9, y=cy*1e-9)); a1, _ = C.grab(m, 1024, e)
    m.specimen.stage.absolute_move(StagePosition(x=cx*1e-9, y=(cy+300)*1e-9)); a2, _ = C.grab(m, 1024, e)
    m.specimen.stage.absolute_move(StagePosition(x=cx*1e-9, y=cy*1e-9))
    print(task, "stage +300nm x -> px shift", C.shift_px(a0, a1), "+300 y ->", C.shift_px(a0, a2), "px", px, flush=True)
    m.optics.focusing.tem.defocus = 0.0
pickle.dump(out, open("/tmp/c313_particles.pkl", "wb"))

import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]                      # this challenge folder
_KIT = os.environ.get("MLM3_CHALLENGES", str(_ROOT.parents[1] / "ext" / "MLM3_Challenges"))
_EDMORE = os.environ.get("EDMORE", str(_ROOT.parents[1] / "ext" / "EDMORE"))
_PORT = int(os.environ.get("TWIN_PORT", "7524"))
import sys, json, time, math, numpy as np, pickle
sys.path.insert(0, _KIT)
sys.path.insert(0, str(_ROOT / "skills"))
from mlm3 import skills as S
import _common as C
import eucentric_height as E
from autoscript_tem_microscope_client.structures import StagePosition
m = S.connect(_PORT); cfg = S._cfg(m)
def last(): return json.loads(cfg.get_value("twin.mtruth"))["last"]
out = []
for seed in (1, 2):
    p, t = S.prepare(m, "raster_count", seed); E.run(m)
    x0, y0, x1, y1 = p["region_nm"]; cx, cy = (x0+x1)/2, (y0+y1)/2
    m.specimen.stage.absolute_move(StagePosition(x=cx*1e-9, y=cy*1e-9))
    C.set_mag(m, 20000); C.spread_beam(m); C.grab(m, 512, 0.2); l0 = last()
    m.specimen.stage.absolute_move(StagePosition(x=(cx+300)*1e-9, y=cy*1e-9)); C.grab(m, 512, 0.2); l1 = last()
    print("seed", seed, "stage +300 x: rendered centre moved", np.round(np.array(l1["centre_nm"]) - np.array(l0["centre_nm"]), 1), "offset", np.round(np.array(l0["centre_nm"]) - [cx, cy], 1), "z um", m.specimen.stage.position.z*1e6, flush=True)
    m.specimen.stage.absolute_move(StagePosition(x=cx*1e-9, y=cy*1e-9))
    for mag, n in ((36000, 2048), (59000, 1024)):
        for df in (0.0, -2e-6, -5e-6):
            C.set_mag(m, mag); m.optics.focusing.tem.defocus = df; C.spread_beam(m); e = C.exposure_for(m, 1500, n=n)
            t0 = time.time(); a, px = C.grab(m, n, e); dt = time.time() - t0; l = last()
            f = l["field_nm"] / 2; c = l["centre_nm"]
            ps = S._particles("Au_on_holey_carbon", c[0]-f, c[1]-f, c[0]+f, c[1]+f)
            print(" ", mag, n, df, "px", round(px, 3), "dt", round(dt, 1), "exp", round(e, 2), "mean", round(a.mean()), "n true in field", len(ps), "keys", [k for k in l if k != "objects"], flush=True)
            out.append(dict(seed=seed, mag=mag, n=n, df=df, px=px, img=a.astype(np.float32), last={k: v for k, v in l.items() if k != "objects"}, parts=[(q["x_nm"], q["y_nm"], q["equivalent_diameter_nm"]) for q in ps]))
    m.optics.focusing.tem.defocus = 0.0
pickle.dump(out, open("/tmp/c313_raster.pkl", "wb"))

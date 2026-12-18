import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]                      # this challenge folder
_KIT = os.environ.get("MLM3_CHALLENGES", str(_ROOT.parents[1] / "ext" / "MLM3_Challenges"))
_EDMORE = os.environ.get("EDMORE", str(_ROOT.parents[1] / "ext" / "EDMORE"))
_PORT = int(os.environ.get("TWIN_PORT", "7524"))
import sys, json, time, math, numpy as np
sys.path.insert(0, _KIT)
sys.path.insert(0, str(_ROOT / "skills"))
sys.path.insert(0, os.path.join(_EDMORE, "vendor", "talos-twin"))
from mlm3 import skills as S
import _common as C
m = S.connect(_PORT)
cfg = S._cfg(m)
def off(tag):
    C.set_mag(m, 20000); C.spread_beam(m); a, px = C.grab(m, 1024, 0.3)
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]; p = m.specimen.stage.position
    print(tag, "offset nm", round(last["centre_nm"][0] - p.x*1e9, 1), round(last["centre_nm"][1] - p.y*1e9, 1), "projector", S.metrics(m)["projector"], "df", round(S.metrics(m)["defocus_nm"]), "rotC", S.metrics(m)["rotationCentre_mrad"], flush=True)
off("start")
m.optics.focusing.tem.defocus = 5e-6; off("df +5um"); m.optics.focusing.tem.defocus = 0.0
from tem_twin3.autoalign import AutoAligner
L = []
al = AutoAligner(m, log=L.append); t0 = time.time(); al.run(fix=True, steps=["proj"]); print("proj step", time.time() - t0, al.results, flush=True)
off("after proj")
print("image_shift", m.optics.deflectors.image_shift)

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
import eucentric_height as E
from autoscript_tem_microscope_client.structures import StagePosition
m = S.connect(_PORT)
p, t = S.prepare(m, "find_particles", 1); E.run(m); C.spread_beam(m)
cfg = S._cfg(m)
for mag, n in ((20000, 1024), (36000, 1024)):
    C.set_mag(m, mag); a, px = C.grab(m, n, 0.3)
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]
    print("mag", mag, "px", px, "stage", m.specimen.stage.position)
    print({k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 300 else str(v)[:300]) for k, v in last.items()})
print("image shift", m.optics.deflectors.image_shift, "metrics projector", S.metrics(m)["projector"])

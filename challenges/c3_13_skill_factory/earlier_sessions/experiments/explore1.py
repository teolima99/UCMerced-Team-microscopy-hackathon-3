import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]                      # this challenge folder
_KIT = os.environ.get("MLM3_CHALLENGES", str(_ROOT.parents[1] / "ext" / "MLM3_Challenges"))
_EDMORE = os.environ.get("EDMORE", str(_ROOT.parents[1] / "ext" / "EDMORE"))
_PORT = int(os.environ.get("TWIN_PORT", "7524"))
import sys, json, time, numpy as np
sys.path.insert(0, _KIT)
from mlm3 import skills as S
from autoscript_tem_microscope_client.enumerations import CameraType
m = S.connect(_PORT)
p, t = S.prepare(m, "eucentric_height", 1)
print("truth", t)
print(json.dumps(S.metrics(m), indent=0)[:3000])
print("stage", m.specimen.stage.position)
print("mag", m.optics.magnification.value)
print([x for x in dir(m.optics) if not x.startswith("_")])
print([x for x in dir(m.optics.apertures) if not x.startswith("_")] if hasattr(m.optics,"apertures") else "no apertures")
print([x for x in dir(m.specimen.stage) if not x.startswith("_")])
print([x for x in dir(m) if not x.startswith("_")])
t0=time.time(); im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2); print(time.time()-t0, im.data.shape, im.data.dtype, im.data.mean(), im.data.std(), im.metadata.binary_result.pixel_size.x)

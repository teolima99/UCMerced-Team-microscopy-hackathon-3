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
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
m = S.connect(_PORT)
e0 = S.metrics(m)["eucentricZ_um"]; z0 = m.specimen.stage.position.z
print("state", e0, z0, m.optics.focusing.tem.defocus, m.optics.intensity, m.optics.magnification.value.nominal)
mags = list(m.optics.magnification.available_values)
m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / 98000)))
fig, ax = plt.subplots(3, 4, figsize=(16, 12))
d = m.optics.deflectors; b0 = d.beam_tilt; print("btilt", b0)
for r, err in enumerate((0.0, 0.5, -15.0)):
    m.specimen.stage.absolute_move(StagePosition(z=z0 + (err - e0)*1e-6))
    for c, (tx, ty) in enumerate(((0, 0), (2e-3, 0), (-2e-3, 0), (0, 2e-3))):
        d.beam_tilt = Point(b0.x+tx, b0.y+ty)
        a, px = C.grab(m, 512, 0.2)
        ax[r, c].imshow(a, cmap="gray", vmin=0, vmax=np.percentile(a, 99.5)); ax[r, c].set_title("err %.1f tilt %.0e %.0e mean %.0f" % (err, tx, ty, a.mean()))
    d.beam_tilt = b0
plt.tight_layout(); plt.savefig("/tmp/c313_tilt.png", dpi=60)
m.specimen.stage.absolute_move(StagePosition(z=z0))

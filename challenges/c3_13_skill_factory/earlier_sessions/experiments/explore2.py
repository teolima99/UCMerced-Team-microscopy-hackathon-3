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
from autoscript_tem_microscope_client.structures import StagePosition
from skimage.registration import phase_cross_correlation
m = S.connect(_PORT)
def img(n=512, e=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x*1e9
for seed in (1, 2):
    p, t = S.prepare(m, "eucentric_height", seed)
    print("seed", seed, "truth", t, "focus", m.optics.focusing.tem.defocus, "stage", m.specimen.stage.position)
    mags = list(m.optics.magnification.available_values)
    print([v.nominal for v in mags])
    for mag in (5000, 20000):
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        a0, px = img()
        print(" mag", mag, "px", px, "mean", a0.mean(), "std", a0.std())
        for deg in (1, 3):
            m.specimen.stage.absolute_move(StagePosition(a=math.radians(deg)))
            a1, _ = img()
            sh = phase_cross_correlation(a0, a1, upsample_factor=4)[0]
            print("  alpha", deg, "shift_nm", sh*px, "expected |z sin a| nm", t["start_um"]*1000*math.sin(math.radians(deg)))
            m.specimen.stage.absolute_move(StagePosition(a=0.0))
    # z move effect on metric
    z0 = m.specimen.stage.position.z
    m.specimen.stage.absolute_move(StagePosition(z=z0+1e-6))
    print(" after z+1um:", S.metrics(m)["eucentricZ_um"], S.metrics(m)["defocus_nm"])
    m.optics.focusing.tem.defocus = 1e-6
    print(" after focus +1um:", S.metrics(m)["eucentricZ_um"], S.metrics(m)["defocus_nm"])

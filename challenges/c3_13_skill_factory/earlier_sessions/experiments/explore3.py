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
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
m = S.connect(_PORT)
def img(n=512, e=0.2):
    t0=time.time(); im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x*1e9, time.time()-t0
p, t = S.prepare(m, "center_c2_aperture", 1)
print("truth", t)
c2 = m.optics.aperture_mechanisms.C2
print("c2 pos", c2.position, c2.insertion_state, c2.aperture)
print("intensity", m.optics.intensity)
try: print("beam_diameter", m.optics.beam_diameter)
except Exception as e: print("no beam_diameter", e)
print("beam shift", m.optics.deflectors.beam_shift)
fig, ax = plt.subplots(2, 4, figsize=(16, 8)); ax = ax.ravel()
a, px, dt = img(); print("px", px, "dt", dt, a.mean(), a.max())
ax[0].imshow(a, cmap="gray"); ax[0].set_title("c2 start")
i0 = m.optics.intensity
k = 1
for bd in (0.05e-6, 0.3e-6, 1e-6, 2.5e-6, 5e-6):
    try:
        m.optics.beam_diameter = bd
        a, px, dt = img()
        print("bd", bd, "intensity", m.optics.intensity, "mean", a.mean(), "max", a.max(), "lit frac", (a > 0.25*np.percentile(a, 99.9)).mean())
        ax[k].imshow(a, cmap="gray"); ax[k].set_title("bd %.2f um" % (bd*1e6)); k += 1
    except Exception as e:
        print("bd fail", e)
plt.savefig("/tmp/c313_c2.png", dpi=70)
# particles
for task in ("find_particles", "raster_count"):
    p, t = S.prepare(m, task, 1)
    print(task, p, t, m.specimen.stage.position, m.optics.focusing.tem.defocus, S.metrics(m)["defocus_nm"], S.metrics(m)["eucentricZ_um"])
    a, px, dt = img(1024, 0.5); print(" px", px, "field", px*1024, "dt", dt, a.mean(), a.std())
    np.save("/tmp/c313_%s.npy" % task, a)
    plt.figure(figsize=(10, 10)); plt.imshow(a, cmap="gray", vmax=np.percentile(a, 99.5)); 
    pos = m.specimen.stage.position; cx, cy = pos.x*1e9, pos.y*1e9
    sample = "MgO_Au_ZnO_powder" if task == "find_particles" else "Au_on_holey_carbon"
    f = px*1024/2
    ps = S._particles(sample, cx-f, cy-f, cx+f, cy+f)
    print(" n particles in field", len(ps), ps[:3])
    tr = S.ms.build(sample).truth(cx-f, cy-f, cx+f, cy+f); print(" truth keys", {k: (len(v) if hasattr(v, "__len__") else v) for k, v in tr.items()})
    for q in ps:
        for sg, col in ((1, "r"), (-1, "c")):
            plt.plot((q["x_nm"]-cx)/px+512, 512-sg*(q["y_nm"]-cy)/px, "+", color=col, ms=4)
    plt.savefig("/tmp/c313_%s.png" % task, dpi=80)
    import collections
    print(" kinds", collections.Counter((q.get("kind"), q.get("material")) for q in ps), "diam", np.percentile([q["equivalent_diameter_nm"] for q in ps], [0, 25, 50, 75, 100]) if ps else None)

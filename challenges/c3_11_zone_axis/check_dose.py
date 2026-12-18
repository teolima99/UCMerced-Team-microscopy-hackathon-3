"""Practice: dose rate of the central diffraction disc estimated on the Flucam against the twin's camera log, one
setting changed at a time. Writes check_dose.csv. Over-exposes the (virtual) BM-Ceta on purpose.
    TWIN_PORT=7611 python check_dose.py [seed]"""
import csv
import sys

from dev_common import *
import solution as sol
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import StagePosition

m, cfg, t0 = start(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 23)
S = sol.Scope(m, "/tmp/c311_out/dose", verbose=False)
m.specimen.stage.absolute_move(StagePosition(a=0.0, b=0.0))
S.find_beam()
m.optics.spot_size_index = 9                 # a small disc in the last camera image: the twin keeps its light in the corners
m.optics.intensity = 0.50
S.screen(False)
m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.01)
m.optics.projector_mode = ProjectorMode.DIFFRACTION
rows = []


def old_estimate():
    """The estimate of the first version: current / area above half maximum, at the camera length in use."""
    d, _ = S.flu(0.01)
    b = sol.ndi.uniform_filter(d - np.median(d), 3)
    r = math.sqrt((b > 0.5 * b.max()).sum() / math.pi) * sol.NATIVE / d.shape[0]
    return float(m.detectors.screen.measure_current()) / sol.E / (math.pi * r * r)


def case(what, spot=9, intensity=0.53, c2="150", cl=0.235):
    m.optics.spot_size_index = spot
    m.optics.intensity = intensity
    S.set_c2(c2)
    S.screen(True)
    S.set_cl(cl)
    old = old_estimate()
    new = S.diffraction_rate()[0] / 1.3                      # without the safety margin
    c = S.set_cl(cl)
    S.screen(False)
    m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.01)
    twin = camlog(cfg)[-1]["peak_rate_e_per_native_px_s"]
    rows.append(dict(changed=what, spot=spot, intensity=intensity, c2_um=c2, camera_length_mm=round(c * 1e3, 1),
                     first_version=round(old, 1), now=round(new / c ** 2, 1), twin=twin))
    print(rows[-1], flush=True)


for cl in (0.05, 0.096, 0.145, 0.235, 0.295, 0.46, 0.73, 1.15, 1.5, 2.05):
    case("camera length", cl=cl)
for s in (3, 5, 7):
    case("spot size", spot=s)
for i in (0.60, 0.51, 0.495, 0.48):
    case("C2 intensity", intensity=i)
for a in ("100", "70", "50"):
    case("C2 aperture", c2=a)
with open("check_dose.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)

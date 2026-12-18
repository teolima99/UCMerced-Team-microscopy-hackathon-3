"""Reference: the manufacturer's own autofocus (AutoScript, beam-tilt autofocus), called again until the focus no longer changes. In focus a
thin specimen shows almost no contrast and the call stops with "no specimen contrast", so it is asked for 2 um under focus and the
objective is then moved back by 2 um; if it finds no contrast at all, the focus is moved 2 um down and it is called again. The organisers' example (contrast minimum), our reference before, is in `reference_published/`."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills"))
import _common as C  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402
from autoscript_tem_microscope_client.structures import RunBeamTiltAutoFocusSettings  # noqa: E402

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "the manufacturer's beam-tilt autofocus to 2 um under focus, then 2 um back", "parameters": {}}


def run(m, under_um=2.0, calls=6):
    f = m.optics.focusing.tem
    C.spread_beam(m)
    for _ in range(calls):
        before = f.defocus
        try:
            m.auto_functions.run_beam_tilt_auto_focus(RunBeamTiltAutoFocusSettings(
                camera_detector=CameraType.BM_CETA, maximum_iterations=6, iterate_to_defocus=-under_um * 1e-6))
        except Exception:
            f.defocus = before - under_um * 1e-6
            continue
        if abs(f.defocus - before) < 0.1e-6:
            break
    f.defocus += under_um * 1e-6
    return {"defocus_m": f.defocus}

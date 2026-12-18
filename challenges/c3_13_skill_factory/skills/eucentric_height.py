"""Eucentric height with stage Z.

The objective is put at its eucentric-focus setting (defocus 0); the specimen is then at the eucentric height when it
is in focus. Focus is found with the beam-tilt image shift, which is linear in the height error and keeps its sign,
so it works tens of micrometres away, where sharpness measures are flat. A coarse bracket at low magnification and a
fine one at high magnification (see _common.bracket_zero); a bracket that fails its own consistency check is repeated
with a wider one and never applied."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402
from autoscript_tem_microscope_client.structures import StagePosition  # noqa: E402

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set stage Z to the eucentric height: objective at eucentric focus, then focus with Z, "
                        "measured by the beam-tilt image shift at two defocused heights.",
         "parameters": {"rounds": "list of (magnification, bracket half-widths to try in um, beam tilt in mrad)"}}


def run(m, rounds=((20000, (25.0, 40.0, 60.0), 3.0), (98000, (6.0, 9.0, 13.0), 5.0))):
    stage = m.specimen.stage
    get = lambda: stage.position.z
    put = lambda z: stage.absolute_move(StagePosition(z=float(z)))

    def prep():
        C.spread_beam(m)
        return C.exposure_for(m)

    m.optics.focusing.tem.defocus = 0.0
    old = m.optics.magnification.value
    log = []
    try:
        for mag, deltas, tilt_mrad in rounds:
            C.set_mag(m, mag)
            for delta_um in deltas:
                z, ratio = C.bracket_zero(m, get, put, delta_um * 1e-6, tilt_mrad * 1e-3, 512, prep)
                ok = abs(ratio - 1.0) < 0.12
                log.append({"mag": mag, "delta_um": delta_um, "z_um": z * 1e6, "span_ratio": ratio, "used": ok})
                if ok:
                    put(z)
                    break
    finally:
        m.optics.magnification.value = old
    return {"z_m": get(), "rounds": log}

"""TEM autofocus with the objective lens.

The beam-tilt image shift is 2 * tilt * defocus: linear, signed, and measurable where the contrast is strong. Two
brackets around the current focus (see _common.bracket_zero), a wide one and a narrow one; each checks itself and a
bracket that fails is repeated wider and never applied."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective lens in TEM imaging from the beam-tilt image shift measured at two "
                        "defocused settings around the current one.",
         "parameters": {"rounds": "list of (bracket half-widths to try in um, beam tilt in mrad)"}}


def run(m, rounds=(((4.0, 6.0, 9.0), 3.0), ((1.5, 2.5, 4.0), 3.0))):
    f = m.optics.focusing.tem
    get = lambda: f.defocus
    put = lambda v: setattr(f, "defocus", float(v))

    def prep():
        C.spread_beam(m)
        return C.exposure_for(m)

    log = []
    for deltas, tilt_mrad in rounds:
        for delta_um in deltas:
            x, ratio = C.bracket_zero(m, get, put, delta_um * 1e-6, tilt_mrad * 1e-3, 512, prep)
            ok = abs(ratio - 1.0) < 0.12
            log.append({"delta_um": delta_um, "defocus_um": x * 1e6, "span_ratio": ratio, "used": ok})
            if ok:
                put(x)
                break
    return {"defocus_m": get(), "rounds": log}

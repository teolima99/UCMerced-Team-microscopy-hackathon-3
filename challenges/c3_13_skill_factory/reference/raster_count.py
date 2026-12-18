"""Reference: the simple way. The stage goes to the middle of the region (its error is ignored), one frame 5 um under the start
focus at the start magnification, dark spots counted and scaled by area to the region. No focus measurement, no registration,
no measurement of the stage axes.

Correction: our first reference (`under_um=0`) took this frame near focus, where 8 nm gold hardly shows, and counted noise:
2.9 times the true number, 0 of 12. Every microscopist defocuses to see small particles, so that was our mistake."""
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills"))
import _common as C  # noqa: E402
from autoscript_tem_microscope_client.structures import StagePosition  # noqa: E402

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "one defocused frame, dark spots scaled by area", "parameters": {"under_um": "underfocus from the start focus"}}


def run(m, region_nm, under_um=5.0):
    x0, y0, x1, y1 = region_nm
    f, i0 = m.optics.focusing.tem, float(m.optics.intensity)
    f0 = f.defocus
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
    try:
        f.defocus = f0 - under_um * 1e-6
        C.spread_beam(m)
        a, px = C.grab(m, 2048, C.exposure_for(m, 8000, n=2048))
    finally:
        f.defocus, m.optics.intensity = f0, i0
    g = ndi.gaussian_filter(a, 2.0 / px) - ndi.gaussian_filter(a, 15.0 / px)
    sd = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-9
    n = ndi.label(g < -6 * sd)[1]
    return {"count": int(round(n * (x1 - x0) * (y1 - y0) / (2048 * px) ** 2))}

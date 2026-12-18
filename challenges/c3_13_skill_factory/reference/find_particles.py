"""Reference: the textbook way, as a user with one hour and the organisers' advice would write it. A picture of the start view and one wide
frame, both 4 um under the start focus; the start view is found on the wide frame by template matching (the kit says: register your images,
do not trust the stage reading); background divided out, threshold with hysteresis, gaps closed, holes filled, specks opened, then area
and fitted ellipse of each dark region. It takes the stage axes on the camera from our skill. What it lacks: a focus measurement, the
splitting of touching objects, and the length model for needles seen at an angle.

Size: round particles by the circle of equal area, needles as a cylinder by the sphere of equal volume, d = (1.5 w^2 L)^(1/3), because the
test defines the size by the volume. The reference before used the area for needles too, had no registration, and one threshold for
all sizes; it found too few needles and too few thin cubes. All values were chosen on practice seeds 9-16."""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import apply_hysteresis_threshold
from skimage.measure import label, regionprops_table

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "One registered frame, threshold, outlines closed and filled, region properties", "parameters": {}}


def flat(a, px, background_nm=70.0):
    a = a.astype(np.float32)
    return cv2.GaussianBlur(a, (0, 0), 1.5) / cv2.GaussianBlur(a, (0, 0), background_nm / px) - 1


def find_view(view, px_view, frame, px):
    """Centre of the start view on the wide frame (pixels from its centre): best match over small rotations."""
    n, k = view.shape[0], px_view / px
    size, mid = int(0.7 * n * k), frame.shape[0] // 2
    reach = size // 2 + int(300 / px)
    part = frame[mid - reach:mid + reach, mid - reach:mid + reach]
    best = (-1.0, None)
    for deg in np.arange(-6, 6.1, 0.5):
        M = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), deg, k)
        M[:, 2] += size / 2 - n / 2
        R = cv2.matchTemplate(part, cv2.warpAffine(view, M, (size, size), flags=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
        _, q, _, at = cv2.minMaxLoc(R)
        if q > best[0]:
            best = (q, np.array(at) + size / 2 - reach)
    return best[1], best[0]


def run(m, size_nm, aspect, half_width_nm=3000.0):
    folder = Path(__file__).resolve().parents[1] / "skills"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("our_find_particles", folder / "find_particles.py")
    ours = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ours)
    C = ours.C
    p0, mag0, i0 = m.specimen.stage.position, m.optics.magnification.value, float(m.optics.intensity)
    f0 = m.optics.focusing.tem.defocus
    try:
        m.optics.focusing.tem.defocus = f0 - 4e-6
        C.spread_beam(m)
        view, px_view = C.grab(m, 1024, C.exposure_for(m, 8000, n=1024))
        C.set_mag(m, 8300)
        C.spread_beam(m)
        a, px = C.grab(m, 4096, C.exposure_for(m, 20000, hi=9.0, n=4096))
        e = C.exposure_for(m, 20000)
        ex, ey, _ = ours.stage_axes(m, 2100.0, lambda: C.grab(m, 512, e))
    finally:
        m.optics.magnification.value, m.optics.intensity = mag0, i0
        m.optics.focusing.tem.defocus = f0
    g = flat(a, px)
    centre, match = find_view(flat(view, px_view), px_view, g, px)
    if match < 0.3:                                             # not found: assume that the picture did not move
        centre = np.zeros(2)
    cubes = aspect[0] < 2 and size_nm[0] >= 20                  # thin cubes: wide gaps in the outline
    disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    sd = 1.4826 * np.median(np.abs(g - np.median(g)))
    dark = cv2.morphologyEx(apply_hysteresis_threshold(-g, 2 * sd, 4 * sd).astype(np.uint8), cv2.MORPH_CLOSE, disc(13 if cubes else 5))
    holes = cv2.connectedComponents(1 - dark, connectivity=4)[1]
    area = np.bincount(holes.ravel()) * px * px
    area[0] = 0
    dark[(holes > 0) & (area[holes] < 130.0 ** 2)] = 1          # outlines, not the holes of the film
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, disc(5 if cubes else 3))
    t = regionprops_table(label(dark), properties=("centroid", "equivalent_diameter_area", "axis_major_length", "axis_minor_length"))
    length, width = t["axis_major_length"] * px, np.maximum(t["axis_minor_length"], 1) * px
    ratio = length / width
    d = np.where(ratio >= 2, (1.5 * width ** 2 * length) ** (1 / 3), t["equivalent_diameter_area"] * px)
    r = (np.column_stack([t["centroid-1"], t["centroid-0"]]) - (a.shape[0] / 2 - 0.5) - centre) * px
    x, y = r @ ex, r @ ey
    k = (d >= size_nm[0]) & (d <= size_nm[1]) & (ratio >= aspect[0]) & (ratio <= aspect[1])
    k &= (np.abs(x) <= half_width_nm) & (np.abs(y) <= half_width_nm)
    return {"positions_nm": np.column_stack([p0.x * 1e9 + x, p0.y * 1e9 + y])[k].tolist(), "centre_nm": (centre * px).tolist(), "match": float(match)}

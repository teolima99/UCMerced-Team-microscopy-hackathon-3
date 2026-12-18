"""Count the particles in a region of the specimen on one wide frame that also shows the start view.

The region is given in the stage coordinates of the start position, but a stage move is not exact: after a move the reading
no longer tells where the picture is. So the stage is never used as a ruler:

1. A picture of the start view. Its centre is the one point whose stage coordinates are known.
2. Focus from the beam-tilt image shift, then 5 um under focus: small Au particles do not show in focus; there each is a dark disc
   with a bright ring.
3. The stage goes about half way to the region, so that one frame at the lowest magnification holds both the start view
   and the whole region. No tiles, therefore no particle on two tiles.
4. The start view is found on that frame by matching the two pictures: this registers the frame, whatever the stage did.
5. The directions of the stage axes on the camera, from two stage moves (only the directions are used, not the lengths).
6. The dark discs whose centre lies in the region are counted."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402
from autoscript_tem_microscope_client.structures import StagePosition  # noqa: E402

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Count particles in a stage region on one wide defocused frame registered on the start view.",
         "parameters": {"region_nm": "[x0, y0, x1, y1] in stage coordinates", "mag": "magnification of the wide frame",
                        "under_um": "underfocus of the frames", "counts": "counts per pixel asked of the wide frame"}}


def find_view(view, px_view, frame, px, angles=np.arange(-3.0, 3.1, 0.5), part=0.7):
    """Where the centre of `view` lies on `frame` (pixels from the centre of `frame`): the central part of the view, scaled and
    turned, is compared with every place of the frame (normalised correlation; frame at half resolution, then a fine step).
    Returns (position, angle, correlation, best correlation elsewhere)."""
    flat = lambda a, p: (a / cv2.GaussianBlur(a, (0, 0), 60.0 / p) - 1.0).astype(np.float32)
    v, f = flat(view.astype(np.float32), px_view), flat(frame, px)
    f2, px2 = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 2 * px
    nv, best = view.shape[0], None

    def template(deg, p):
        n, t, k = int(part * nv * px_view / p) // 2 * 2, np.radians(deg), p / px_view
        M = k * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        off = np.array([nv / 2.0 - 0.5] * 2) - M @ np.array([n / 2.0 - 0.5] * 2)
        return cv2.warpAffine(v, np.column_stack([M, off]), (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    for deg in angles:
        T = template(deg, px2)
        R = cv2.matchTemplate(f2, T, cv2.TM_CCOEFF_NORMED)
        _, q, _, at = cv2.minMaxLoc(R)
        if best is None or q > best[2]:
            n, r = T.shape[0], int(100.0 / px2)
            R[max(0, at[1] - r):at[1] + r + 1, max(0, at[0] - r):at[0] + r + 1] = -1
            best = (np.array(at) + n / 2.0 - f2.shape[0] / 2.0, float(deg), q, float(R.max()))
    c, deg, q, other = best
    T = template(deg, px)                                           # full resolution, around the place found
    n, r = T.shape[0], 8
    x, y = (2 * c + frame.shape[0] / 2.0 - n / 2.0).round().astype(int) - r
    if min(x, y) >= 0 and max(x, y) + n + 2 * r <= frame.shape[0]:
        R = cv2.matchTemplate(f[y:y + n + 2 * r, x:x + n + 2 * r], T, cv2.TM_CCOEFF_NORMED)
        i, j = cv2.minMaxLoc(R)[3]
        fine = np.zeros(2)
        if 0 < i < 2 * r and 0 < j < 2 * r:                         # parabola through the neighbours of the peak
            for k, (lo, hi) in enumerate(((R[j, i - 1], R[j, i + 1]), (R[j - 1, i], R[j + 1, i]))):
                fine[k] = 0.5 * (lo - hi) / min(lo - 2 * R[j, i] + hi, -1e-9)
        return np.array([x + i, y + j]) + fine + n / 2.0 - frame.shape[0] / 2.0, deg, q, other
    return 2 * c, deg, q, other


def stage_axes(m, move_nm, shot):
    """Unit vectors of the stage x and y axes on the camera, from one move along each. Only the direction of a move is used.
    Returns (ex, ey, how far the two are from a right angle in degrees, worst match)."""
    stage = m.specimen.stage
    p, dirs, worst = stage.position, [], 1.0
    last, _ = shot()
    for ax in ("x", "y"):
        stage.absolute_move(StagePosition(**{ax: getattr(p, ax) + move_nm * 1e-9}))
        a, px = shot()
        d, _, q, other = find_view(last, px, a, px, angles=(0.0,), part=0.5)      # the picture moves against the stage
        dirs.append(np.arctan2(*(-d * np.sign(move_nm))[::-1]))
        worst, last = min(worst, q - other), a
    hand = 1.0 if np.sin(dirs[1] - dirs[0]) > 0 else -1.0
    skew = float(np.angle(np.exp(1j * (dirs[1] - hand * np.pi / 2 - dirs[0]))))
    t = dirs[0] + skew / 2
    return np.array([np.cos(t), np.sin(t)]), hand * np.array([-np.sin(t), np.cos(t)]), float(np.degrees(skew)), float(worst)


def focus_error(m, brackets_um, tilt_rad=5e-3):
    """Objective setting (m) at which the specimen is in focus; the first bracket that passes its own check."""
    f = m.optics.focusing.tem
    tried = []
    for d in brackets_um:
        z, ratio = C.bracket_zero(m, lambda: f.defocus, lambda v: setattr(f, "defocus", float(v)), d * 1e-6, tilt_rad, 1024,
                                  lambda: C.exposure_for(m, 4000, n=1024))
        tried.append({"bracket_um": d, "focus_um": z * 1e6, "span_ratio": ratio})
        if abs(ratio - 1.0) < 0.12:
            return z, tried
    return None, tried


def run(m, region_nm, mag=7300, under_um=5.0, counts=20000.0, brackets_um=(6.0, 10.0, 15.0)):
    x0, y0, x1, y1 = [float(v) for v in region_nm]
    o, stage = m.optics, m.specimen.stage
    f = o.focusing.tem
    mag0, i0, f0, p0 = o.magnification.value, float(o.intensity), f.defocus, stage.position
    start = np.array([p0.x, p0.y]) * 1e9
    target = np.array([x0 + x1, y0 + y1]) / 2 - start                # region centre from the start point, nm
    half = np.array([x1 - x0, y1 - y0]) / 2
    try:
        C.spread_beam(m)
        focus, tried = focus_error(m, brackets_um)
        f.defocus = (f0 if focus is None else focus) - under_um * 1e-6
        C.spread_beam(m)
        view, px_view = C.grab(m, 1024, C.exposure_for(m, 8000, n=1024))
        # half way between the far edge of the region and the far side of a 1.2 um patch around the start point
        lo, hi = np.minimum(target - half, -600.0), np.maximum(target + half, 600.0)
        mid = (lo + hi) / 2
        stage.absolute_move(StagePosition(x=(start[0] + mid[0]) * 1e-9, y=(start[1] + mid[1]) * 1e-9))
        C.set_mag(m, mag)
        C.spread_beam(m)
        frame, px = C.grab(m, 4096, C.exposure_for(m, counts, hi=9.0, n=4096))
        frame = frame.astype(np.float32)
        origin, turn, match, other = find_view(view, px_view, frame, px)
        o.magnification.value = mag0
        C.spread_beam(m)
        e = C.exposure_for(m, 8000, n=1024)
        axes = []
        for move in (700.0, -700.0, 450.0):
            axes.append(stage_axes(m, move, lambda: C.grab(m, 1024, e)))
            if abs(axes[-1][2]) < 1.0:                               # the two axes came out at right angles: accepted
                break
        ex, ey, skew, _ = min(axes, key=lambda a: abs(a[2]))
    finally:
        o.magnification.value = mag0
        o.intensity = i0
        f.defocus = f0
    t = -np.radians(turn)                                            # the axes were measured at the magnification of the view
    Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    ex, ey = Q @ ex, Q @ ey
    b = (C.dark_blobs(frame, px) + 0.5 - frame.shape[0] / 2.0 - origin) * px          # nm from the start point, camera axes
    x, y = start[0] + b @ ex, start[1] + b @ ey
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    corners = [origin + ((cx - start[0]) * ex + (cy - start[1]) * ey) / px for cx in (x0, x1) for cy in (y0, y1)]
    cut = float(np.abs(corners).max() - frame.shape[0] / 2.0) * px                     # > 0: part of the region is off the frame
    return {"count": int(inside.sum()), "match": match, "match_elsewhere": other, "view_turn_deg": turn,
            "origin_nm": (origin * px).tolist(), "expected_nm": (-(mid[0] * ex + mid[1] * ey)).tolist(), "region_off_frame_nm": cut, "pixel_nm": px,
            "focus": tried, "axes_deg": float(np.degrees(np.arctan2(ex[1], ex[0]))), "axes_skew_deg": skew}

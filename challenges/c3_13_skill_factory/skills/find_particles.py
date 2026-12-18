"""Positions of the particles of a given size and shape around the start position.

1. A picture of the start view: positions are counted from its centre, because stage moves are not exact.
2. Focus from the beam-tilt image shift, then 4 um under focus: thin oxide particles show a dark outline there.
3. One long-exposure frame at the highest magnification whose field holds the whole region; it is registered on the start
   view, because changing the magnification moves the picture by some nanometres.
4. The direction of the stage axes on the camera, from two stage moves. Only their direction is used: the length of a
   stage move is not reliable.
5. Dark outlines are closed and filled; objects that touch a film edge or a neighbour are opened. Round particles: diameter of
   the circle of equal area. Needles: cylinder of the measured width; a needle seen at an angle looks short, so its
   length is at least the width times the aspect ratio typical of this frame."""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402
from autoscript_tem_microscope_client.structures import StagePosition  # noqa: E402

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Positions (stage nm) of the particles in a size and aspect range, from one defocused overview "
                        "registered on the start view.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max] length / width",
                        "half_width_nm": "half side of the square searched around the start position",
                        "under_um": "underfocus of the overview"}}


def register(view, px_view, frame, px):
    """Where the centre of `view` lies on `frame` (pixels of `frame`), with the rotation between the two searched."""
    def match(view, px_view, deg):
        n, c = view.shape[0], frame.shape[0] / 2.0 - 0.5
        t, k = np.radians(deg), px_view / px
        M = k * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        off = np.array([c, c]) - M @ np.array([n / 2.0 - 0.5] * 2)
        part = cv2.warpAffine(frame, np.column_stack([M, off]), (n, n), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
        s, q = C.image_shift(view, part, px_view, low_pass_nm=px_view, background_nm=60.0, quality=True)
        return q, float(deg), np.array([c, c]) + M @ (s / px_view)
    n = view.shape[0] // 2
    half = view.reshape(n, 2, n, 2).mean(axis=(1, 3))
    best = max((match(half, 2 * px_view, d) for d in range(-6, 7)), key=lambda t: t[0])    # image rotation differs
    best = max((match(view, px_view, best[1] + d) for d in (-0.5, 0.0, 0.5)), key=lambda t: t[0])   # between steps
    return best[2], best[1], best[0]


def stage_axes(m, move_nm, shot):
    """Directions (unit vectors on the camera) of the stage x and y axes. Only the direction of each move is used."""
    stage = m.specimen.stage
    p = stage.position
    dirs, last = [], shot()[0]
    for ax in ("x", "y"):
        stage.absolute_move(StagePosition(**{ax: getattr(p, ax) + move_nm * 1e-9}))
        a, px = shot()
        s = -C.image_shift(last, a, px, low_pass_nm=0.5 * px, background_nm=100.0)   # the content moves against the stage
        dirs.append(np.arctan2(s[1], s[0]))
        last = a
    stage.absolute_move(StagePosition(x=p.x, y=p.y))
    hand = 1.0 if np.sin(dirs[1] - dirs[0]) > 0 else -1.0
    d = float(np.angle(np.exp(1j * (dirs[1] - hand * np.pi / 2 - dirs[0]))))          # 0 if the axes are at 90 degrees
    t = dirs[0] + d / 2
    return np.array([np.cos(t), np.sin(t)]), hand * np.array([-np.sin(t), np.cos(t)]), float(np.degrees(d))


def segment(a, px, close_nm, k=3.5, bg_nm=80.0, min_nm=5.0, max_nm=300.0):
    """Dark objects: rows of (x, y, long side, short side, area); pixels for x, y and nm, nm^2 for the rest."""
    s = ndi.gaussian_filter(a.astype(np.float32), 1.0)
    n = int(bg_nm / px) | 1
    w = np.ones_like(s)
    for _ in range(2):                                        # background without the objects themselves
        g = s * ndi.uniform_filter(w, n) / ndi.uniform_filter(s * w, n) - 1.0
        dark = g < -k * 1.4826 * np.median(np.abs(g))
        w = np.where(ndi.binary_dilation(dark, iterations=3), 1e-3, 1.0).astype(np.float32)
    disc = lambda nm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(nm / 2 / px)) + 1,) * 2)
    f = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, disc(close_nm))
    holes, nh = ndi.label(f == 0)
    size = np.bincount(holes.ravel(), minlength=nh + 1) * px * px
    size[0] = np.inf
    f[size[holes] < 130.0 ** 2] = 1                           # closed outlines, not the holes of the film
    opened = cv2.morphologyEx(f, cv2.MORPH_OPEN, disc(10.0))   # thinner than 10 nm: film edges, bridges
    out = []

    def add(mask, x0, y0, whole):
        area = mask.sum() * px * px
        if area < 0.785 * min_nm ** 2:
            return
        c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        (cx, cy), (u, v), _ = cv2.minAreaRect(c)
        u, v = (max(u, v) + 1) * px, (min(u, v) + 1) * px
        if whole and (u > max_nm or area < 0.62 * u * v):      # no simple shape: look at its thick parts
            lab, _ = ndi.label(opened[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] * mask)
            for j, sl in enumerate(ndi.find_objects(lab), 1):
                add(lab[sl] == j, x0 + sl[1].start, y0 + sl[0].start, False)
        elif u <= max_nm:
            out.append((x0 + cx, y0 + cy, u, v, area))

    lab, _ = ndi.label(f, np.ones((3, 3)))
    for j, sl in enumerate(ndi.find_objects(lab), 1):
        add(lab[sl] == j, sl[1].start, sl[0].start, True)
    return np.array(out).reshape(-1, 5)


def select(obj, size_nm, aspect):
    """Objects in the size and aspect range (see the module text for the two size models)."""
    u, v, area = obj[:, 2], obj[:, 3], obj[:, 4]
    ratio = u / v
    needle = ratio > 2.0
    good = needle & (area > 0.75 * u * v)
    typical = np.percentile(ratio[good], 75) if good.sum() >= 10 else 0.0
    ratio = np.where(needle, np.maximum(ratio, typical), ratio)
    d = np.where(needle, v * (1.5 * ratio) ** (1 / 3.0), np.sqrt(4 * area / np.pi))
    shape = needle if aspect[0] >= 2.0 else ((u / v >= aspect[0]) & ~needle)
    return shape & (d >= size_nm[0]) & (d <= size_nm[1]), d, float(typical)


def run(m, size_nm, aspect, half_width_nm=3000.0, under_um=4.0, counts=20000.0):
    o, stage = m.optics, m.specimen.stage
    f = o.focusing.tem
    mag0, i0, f0, p0 = o.magnification.value, float(o.intensity), f.defocus, stage.position
    try:
        C.spread_beam(m)
        view, px_view = C.grab(m, 1024, C.exposure_for(m, 8000, n=1024))
        focus, ratio = C.bracket_zero(m, lambda: f.defocus, lambda v: setattr(f, "defocus", float(v)), 6e-6, 5e-3, 512,
                                      lambda: C.exposure_for(m, 4000))
        if abs(ratio - 1.0) > 0.12:
            focus = f0                                        # not a valid measurement: stay at the start focus
        f.defocus = focus - under_um * 1e-6
        nominal0 = mag0.nominal
        limit = nominal0 * view.shape[0] * px_view / (2.3 * half_width_nm)
        vals = [v for v in o.magnification.available_values if v.nominal <= limit]
        if vals:
            o.magnification.value = max(vals, key=lambda v: v.nominal)
        o.intensity = float(np.clip(2 * o.intensity - i0, 0.05, 0.95))    # a wider field needs a wider beam
        C.spread_beam(m)
        frame, px = C.grab(m, 4096, C.exposure_for(m, counts, hi=9.0, n=4096))
        frame = frame.astype(np.float32)
        centre, turn, quality = register(view, px_view, frame, px)
        middle = np.array([frame.shape[0] / 2.0 - 0.5] * 2)
        if quality < 12 or np.hypot(*(centre - middle)) * px > 100.0:
            centre, turn = middle, None                       # start view without particles: assume no movement
        e = C.exposure_for(m, counts)
        for move in (0.7, 0.4, 0.2):
            ex, ey, skew = stage_axes(m, move * half_width_nm, lambda: C.grab(m, 512, e))
            if abs(skew) < 1.0:                               # the two axes came out at right angles: accepted
                break
    finally:
        o.magnification.value = mag0
        o.intensity = i0
        f.defocus = f0
    obj = segment(frame, px, close_nm=14.0 if aspect[0] < 2 else 8.0)
    keep, d, typical = select(obj, size_nm, aspect)
    r = (obj[:, :2] - centre) * px                            # nm from the centre of the start view, camera axes
    x, y = r @ ex, r @ ey
    keep &= (np.abs(x) <= half_width_nm) & (np.abs(y) <= half_width_nm)
    return {"positions_nm": np.column_stack([p0.x * 1e9 + x, p0.y * 1e9 + y])[keep].tolist(), "objects": len(obj),
            "selected": int(keep.sum()), "pixel_nm": px, "focus_um": focus * 1e6, "focus_check": ratio,
            "axes_deg": float(np.degrees(np.arctan2(ex[1], ex[0]))), "axes_skew_deg": skew, "view_turn_deg": turn,
            "view_offset_nm": ((centre - (frame.shape[0] / 2 - 0.5)) * px).tolist(), "view_match": quality,
            "typical_needle_ratio": typical}

"""Light-correcting filter for the 24-well plate. correct(image, info) -> corrected image, wells not to trust.

1. The bare plastic between four wells shows the light, but it also glows with the colour of those wells:
       plastic seen = light x pattern + B x (mean colour of the four wells)          (linear light, per channel)
   We subtract the glow before reading the light. B and the fixed pattern of the plate are in params.npz (calibrate.py).
2. Each channel is divided by the light; a gentle brightness slope across the plate is removed.
3. A small classifier looks at the texture inside and around each well and names the spoiled ones (train_flags.py).
"""
import os

import numpy as np

PAR = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.npz"))
WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]


def to_linear(v):
    v = np.asarray(v, float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def to_srgb(v):
    v = np.clip(v, 0, 1)
    return 255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def well_medians(image, centres, radius):
    out = np.zeros((24, 3))
    for k, (x, y) in enumerate(centres):
        b, d = patch(image, x, y, radius)
        out[k] = np.median(b[d <= radius], axis=0) if b.size else 0
    return out


def patch(image, x, y, half):
    x, y, half = int(round(x)), int(round(y)), int(round(half))
    y0, x0 = max(0, y - half), max(0, x - half)
    b = image[y0:y + half + 1, x0:x + half + 1]
    yy, xx = np.mgrid[y0:y0 + b.shape[0], x0:x0 + b.shape[1]]
    return b, np.hypot(xx - x, yy - y)


def plastic_spots(image, centres):
    """The 15 points between four wells: position in plate units, median colour."""
    c = np.asarray(centres, float).reshape(4, 6, 2)
    nodes = (c[:-1, :-1] + c[1:, :-1] + c[:-1, 1:] + c[1:, 1:]) / 4
    seen = []
    for x, y in nodes.reshape(-1, 2):
        b, _ = patch(image, x, y, 3)
        seen.append(np.median(b.reshape(-1, 3), axis=0) if b.size else np.zeros(3))
    return np.array(seen)


NODE_Y, NODE_X = [a.ravel() for a in np.mgrid[-1:2, -2:3].astype(float)]
WELL_Y, WELL_X = [a.ravel() - o for a, o in zip(np.mgrid[0:4, 0:6].astype(float), (1.5, 2.5))]


def light(spots, wells, b, pattern, ridge=30.0):
    """Log light per channel at the plate centre, and the log slope per well in x and y."""
    w = to_linear(wells).reshape(4, 6, 3)
    glow = (w[:-1, :-1] + w[1:, :-1] + w[:-1, 1:] + w[1:, 1:]).reshape(-1, 3) / 4
    v = np.log(np.maximum(to_linear(spots) - b * glow, 1e-3)) - pattern[:, None]
    good = (spots < 250) & (spots.min(1) > 40)[:, None]
    for k in range(3):
        if good[:, k].sum() < 4:
            good[:, k] = True
    A, weight, slope = np.c_[NODE_X, NODE_Y], good.astype(float), np.zeros(2)
    for _ in range(12):  # robust fit: a spot under a reflection or a hand loses its weight
        flat = v - (A @ slope)[:, None]
        level = (weight * flat).sum(0) / np.maximum(weight.sum(0), 1e-9)
        s = weight.sum(1)
        slope = np.linalg.solve((A * s[:, None]).T @ A + ridge * np.eye(2), A.T @ (weight * (v - level)).sum(1))
        r = v - level - (A @ slope)[:, None]
        weight = good / (1 + (r / (2 * (1.48 * np.median(abs(r[good])) + 0.01))) ** 2)
    flat = v - (A @ slope)[:, None]
    return np.array([np.median(flat[good[:, k], k]) for k in range(3)]), slope


def features(image, centres, radius):
    """What a well looks like inside and around its circle, relative to its own median colour and to the plate's rims."""
    rows = []
    for x, y in centres:
        b, d = patch(image, x, y, 1.4 * radius)
        if b.size == 0:
            rows.append(np.zeros(20))
            continue
        b = b.astype(float)
        yy, xx = np.mgrid[:b.shape[0], :b.shape[1]]
        cy, cx = min(y, int(round(1.4 * radius))), min(x, int(round(1.4 * radius)))
        ang = np.arctan2(yy - cy, xx - cx)
        inside = d <= radius
        med = np.median(b[inside], axis=0)
        dev = abs(b - med).max(2)
        ins = dev[inside]
        quad = [np.median(b[inside & (d > 0.3 * radius) & (abs(np.angle(np.exp(1j * (ang - t)))) < np.pi / 4)], axis=0) for t in np.arange(4) * np.pi / 2]
        core = np.median(b[d < 0.18 * radius], axis=0)
        mid = np.median(b[(d > 0.3 * radius) & (d < 0.5 * radius)], axis=0)
        outer = np.median(b[(d > 0.7 * radius) & (d < radius)], axis=0)
        band = b[inside & (abs(yy - cy) < 0.15 * radius)]
        ring = b[(d > radius) & (d < 1.4 * radius)].mean(1)
        lo, hi = np.percentile(ring, [15, 75])
        rows.append(np.r_[[(ins > t).mean() for t in (12, 25, 50, 90)], np.percentile(ins, [50, 75, 90]) / 100,
                          abs(quad[0] - quad[2]).max() / 100, abs(quad[1] - quad[3]).max() / 100, abs(core - mid).max() / 100, abs(mid - outer).max() / 100,
                          abs(core - outer).max() / 100, np.percentile(abs(band - med).max(1), 60) / 100, (b[inside].min(1) > 225).mean(), med.max() / 255,
                          (med.max() - med.min()) / 255, lo / 255, hi / 255, np.std(ring) / 100, med.mean() / 255])
    return np.array(rows)


def compare(rows):
    """Keep the texture (not the colour), add the difference from the typical well of this photo, and the white rim against the best rims."""
    plate = np.asarray(rows).reshape(-1, 24, 20)
    texture, rim = plate[..., :14], plate[..., 17:18]
    out = [texture, texture - np.median(texture, axis=1, keepdims=True), rim / np.maximum(np.percentile(rim, 90, axis=1, keepdims=True), 0.01)]
    return np.concatenate(out, axis=-1).reshape(-1, 29)


def spoiled(rows):
    h = (compare(rows) - PAR["mean"]) / PAR["sd"]
    for k in range(int(PAR["layers"])):
        h = h @ PAR[f"w{k}"] + PAR[f"b{k}"]
        if k + 1 < int(PAR["layers"]):
            h = np.maximum(h, 0)
    return h[:, 0] > float(PAR["cut"])


def correct(image, info):
    centres = [info["wells"][w] for w in WELLS]
    radius = float(np.median([info["radius"][w] for w in WELLS]))
    b, good_light = float(PAR["b"]), np.asarray(info["plastic"], float)
    level, slope = light(plastic_spots(image, centres), well_medians(image, centres, radius), b, PAR["pattern"])
    gain = (1 - b) * to_linear(good_light) / np.exp(level)  # the target: plastic among wells as white as itself
    c = np.asarray(centres, float)  # plate position of every pixel, from the well grid
    A = np.linalg.lstsq(np.c_[c, np.ones(24)], np.c_[WELL_X, WELL_Y], rcond=None)[0] @ slope
    h, w = image.shape[:2]
    tilt = np.clip(A[0] * np.arange(w)[None, :] + A[1] * np.arange(h)[:, None] + A[2], -0.3, 0.3)
    out = to_linear(np.arange(256))[image] * (gain * np.exp(-tilt)[..., None])
    out = (to_srgb(out) + 0.5).astype(np.uint8)
    flags = [w for w, s in zip(WELLS, spoiled(features(image, centres, radius))) if s] if "cut" in PAR else []
    return out, flags

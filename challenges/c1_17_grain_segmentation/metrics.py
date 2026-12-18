"""Scores and grain sizes."""
import numpy as np
from scipy import ndimage as ndi

from channels import edges

NM = 1.953125


def grain_f1(true, pred, iou=0.5):
    """Share of grains recovered one to one: overlap / union above 0.5 (F1 of grains)."""
    t, p = np.unique(true, return_inverse=True)[1].ravel(), np.unique(pred, return_inverse=True)[1].ravel()
    nt, np_ = t.max() + 1, p.max() + 1
    c = np.bincount(t * np_ + p, minlength=nt * np_).reshape(nt, np_)
    u = c.sum(1, keepdims=True) + c.sum(0, keepdims=True) - c
    return 2 * float((c / u > iou).sum()) / (nt + np_)


def boundary_f1(true, pred, tol=2):
    """Boundary pixels within `tol` pixels (4 nm) of the other map."""
    a, b = edges(true), edges(pred)
    if not a.any() or not b.any():
        return 0.0
    pr = (ndi.distance_transform_edt(~a)[b] <= tol).mean()
    re = (ndi.distance_transform_edt(~b)[a] <= tol).mean()
    return float(2 * pr * re / (pr + re + 1e-9))


def diameters(lab):
    """Equivalent diameters (nm) of the grains that do not touch the border, each with the weight that corrects the loss of
    large grains at the border (Miles-Lantuejoul)."""
    lab = np.unique(lab, return_inverse=True)[1].reshape(lab.shape) + 1
    n = lab.max()
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    d, w = [], []
    H, W = lab.shape
    for i, s in enumerate(ndi.find_objects(lab), 1):
        if s is None or i in border:
            continue
        a = (lab[s] == i).sum()
        if a < 4:
            continue
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start
        d.append(2 * np.sqrt(a / np.pi) * NM)
        w.append(H * W / ((H - hh + 1) * (W - ww + 1)))
    return np.array(d), np.array(w)


def mean_diameter(lab):
    d, w = diameters(lab)
    return float((d * w).sum() / w.sum()) if len(d) else np.nan


def relief(z, lab):
    """{label: mean height of the centre minus mean height of the rim} for the outlines of 20 pixels or more inside the image.
    Below zero = a hollow. z is smoothed by one pixel first."""
    z, out = ndi.gaussian_filter(z, 1), {}
    H, W = lab.shape
    for i, s in enumerate(ndi.find_objects(lab), 1):
        if s is None or s[0].start == 0 or s[1].start == 0 or s[0].stop == H or s[1].stop == W:
            continue
        m = np.pad(lab[s] == i, 1)
        if m.sum() < 20:
            continue
        d = ndi.distance_transform_edt(m)[1:-1, 1:-1]
        out[i] = float(z[s][d >= 0.6 * d.max()].mean() - z[s][(d > 0) & (d <= 1.5)].mean())
    return out


def without_hollows(z, lab):
    """diameters() of the outlines that are not hollows, with the same border correction."""
    (H, W), box, d, w = lab.shape, ndi.find_objects(lab), [], []
    for i, r in relief(z, lab).items():
        if r >= 0:
            s = box[i - 1]
            d.append(2 * np.sqrt((lab[s] == i).sum() / np.pi) * NM)
            w.append(H * W / ((H - s[0].stop + s[0].start + 1) * (W - s[1].stop + s[1].start + 1)))
    return np.array(d), np.array(w)


def percentiles(d, w, q=(0.1, 0.5, 0.9)):
    o = np.argsort(d)
    return np.interp(q, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), d[o])

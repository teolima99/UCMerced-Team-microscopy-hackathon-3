"""HH series: registered, binary map of the domains that have not switched yet, one per frame."""
import numpy as np
from scipy import ndimage as ni
from skimage.registration import phase_cross_correlation

PX = 10.0 / 250.5          # um per pixel of the rendered panel (10 um over 250.5 pixels)
MIN_PX = 20                # smaller islands are treated as noise


def signed_signal(amp, phase):
    """Project amplitude and phase on the common piezoresponse axis: > 0 switched, < 0 not switched."""
    z = amp * np.exp(1j * np.deg2rad(phase))
    x = np.real(z * np.exp(-0.5j * np.angle((z ** 2).sum())))
    return x if np.median(x) > 0 else -x


def clean(a):
    """Remove islands smaller than MIN_PX of either state."""
    a = a.copy()
    for state in (True, False):
        lab, _ = ni.label(a == state)
        a[(np.bincount(lab.ravel()) < MIN_PX)[lab] & (lab > 0)] = not state
    return a


def load(path, sigma=1.2, register=True):
    d = np.load(path)
    x, h, v, t = signed_signal(d["HH_amplitude"], d["HH_phase"]), d["HH_height"], d["HH_bias"], d["HH_time"]
    hp = [(a - ni.gaussian_filter(a, 8))[8:-8, 8:-8] for a in h]
    shift = np.zeros((len(v), 2))
    if register:                                         # each frame on frame 0, through its neighbours
        step = [phase_cross_correlation(hp[i - 1], hp[i], upsample_factor=20)[0] for i in range(1, len(v))]
        shift[1:] = np.cumsum(step, 0)
    x = np.stack([ni.shift(a, s, order=1, mode="nearest") for a, s in zip(x, shift)])
    h = np.stack([ni.shift(a, s, order=1, mode="nearest") for a, s in zip(h, shift)])
    m = np.stack([ni.gaussian_filter(a, sigma) < 0 for a in x])
    m = np.stack([clean(a) for a in m])
    c = slice(3, -3)                                     # without the edge, spoiled by the registration
    return dict(x=x[:, c, c], h=h[:, c, c], v=v, t=t, m=m[:, c, c], shift=shift)


def regions(shape=(242, 242)):
    """Three parts of the image, drawn by hand along the grain boundaries seen in topography (um)."""
    from matplotlib.path import Path
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    pts = np.c_[xx.ravel() + 3, yy.ravel() + 3] * PX      # 3 pixels of edge were cut
    a = Path([(0, 10), (5.2, 10), (5.6, 6.95), (4.4, 6.15), (2.5, 5.25), (0, 6.95)]).contains_points(pts).reshape(shape)
    b = Path([(5.6, 6.95), (10, 7), (10, 0), (2.3, 0), (3.0, 4.3), (3.6, 5.8), (4.4, 6.15)]).contains_points(pts).reshape(shape)
    return {"striped grain": a, "central grain": b & ~a, "lower left": ~(a | b)}


def wall_length(m):
    """Length of the walls in um (Cauchy-Crofton, 4 directions); the edge of the image is not a wall."""
    n = (m[1:] != m[:-1]).sum() + (m[:, 1:] != m[:, :-1]).sum()
    d = (m[1:, 1:] != m[:-1, :-1]).sum() + (m[1:, :-1] != m[:-1, 1:]).sum()
    return np.pi / 8 * (n + d / np.sqrt(2)) * PX

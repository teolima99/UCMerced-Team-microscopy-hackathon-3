"""Descriptors that are compared with the learned one. Spins: (n, 30, 30), the atoms inside the image."""
import itertools

import numpy as np
from scipy.ndimage import uniform_filter

SHELLS = [(0, 1), (1, 1), (0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (0, 4), (2, 3), (3, 3), (0, 6), (0, 8)]

BLOB = np.exp(-np.array([1.5, .5, .5, 1.5]) ** 2 / (2 * 1.1 ** 2))
BLOB /= BLOB.sum()


def corr(s, dy, dx):
    """Mean of s(r) s(r + d) inside the image."""
    h, w = s.shape[1:]
    a = s[:, :h - dy, max(0, -dx):w - max(0, dx)]
    b = s[:, dy:, max(0, dx):w + min(0, dx)]
    return (a * b).mean((1, 2))


def shell(s, d):
    """Average over all directions that the square symmetry makes equivalent."""
    v = {(y, x) for a, b in [d, d[::-1]] for y, x in itertools.product((a, -a), (b, -b)) if y > 0 or (y == 0 and x > 0)}
    return np.mean([corr(s, *e) for e in v], 0)


def canonical(center, nb):
    rot = [nb[i:] + nb[:i] for i in range(4)]
    ref = (nb[0], nb[3], nb[2], nb[1])
    return center, min(rot + [ref[i:] + ref[:i] for i in range(4)])


def twelve(s):
    """The organisers' codebook: shares of the 12 symmetry-distinct configurations of an atom and its 4 neighbours."""
    keys = [canonical(c, n) for c in (0, 1) for n in itertools.product((0, 1), repeat=4)]
    names = sorted(set(keys))
    lut = np.array([names.index(k) for k in keys])
    t = (s > 0).astype(int)
    code = 16 * t[:, 1:-1, 1:-1] + 8 * t[:, :-2, 1:-1] + 4 * t[:, 1:-1, 2:] + 2 * t[:, 2:, 1:-1] + t[:, 1:-1, :-2]
    lab = lut[code].reshape(len(s), -1)
    return np.stack([(lab == i).mean(1) for i in range(12)], 1)


def physics(s):
    s = s.astype(np.float32)
    m = s.mean((1, 2))
    c = np.stack([shell(s, d) for d in SHELLS], 1)
    mm = np.stack([m, abs(m)], 1)
    return {"magnetisation": mm, "energy, nearest": c[:, :1], "energies, nearest + next": c[:, :2],
            "energies, x + y + diagonal": bonds(s) / s[0].size, "correlation function": c, "12 configurations (organisers)": twelve(s),
            "all physics": np.concatenate([mm, c, twelve(s)], 1)}


def bonds(s):
    """Sums over x, y and diagonal bonds: the sufficient statistics of the model (up to the border)."""
    s = s.astype(np.float32)
    n = s[0].size
    return n * np.stack([corr(s, 0, 1), corr(s, 1, 0), corr(s, 1, 1) + corr(s, 1, -1)], 1)


def brightness(img, start):
    """Brightness of each atom above the slow background, when pitch and lattice offset are known: (n, 30, 30)."""
    out = np.empty((len(img), 30, 30))
    for i, (x, (y0, x0)) in enumerate(zip(img, start)):
        x = np.pad(x, 2, mode="reflect")
        a, b = [2 + (0, -1, 2, 1)[o] for o in (y0, x0)]              # first cell of 4 x 4 pixels with its atom inside
        cell = x[a:a + 120, b:b + 120].reshape(30, 4, 30, 4)
        v = np.einsum("iajb,a,b->ij", cell, BLOB, BLOB)
        # slow background: the corners of the cells, averaged over 5 x 5 cells
        out[i] = v - uniform_filter(cell[:, ::3, :, ::3].mean((1, 3)), 5)
    return out


def read_atoms(img, start, guard=1.9):
    """Spins from the image: Otsu's threshold on the brightness of the atoms.
    guard: where the two groups are too close, all atoms are of one kind and it returns +1 (a split Gaussian gives 1.3)."""
    out = np.empty((len(img), 30, 30), np.int8)
    for i, v in enumerate(brightness(img, start)):
        w = np.sort(v.ravel())
        k = np.arange(1, w.size)
        c = np.cumsum(w)[:-1]
        lo, hi = c / k, (w.sum() - c) / (w.size - k)
        j = np.argmax(k * (w.size - k) * (hi - lo) ** 2)
        split = w[:j + 1].std() + w[j + 1:].std() + 1e-9
        out[i] = 1 if hi[j] - lo[j] < guard * split else np.where(v > (w[j] + w[j + 1]) / 2, 1, -1)
    return out


def power_spectrum(img):
    f = np.log(abs(np.fft.rfft2(img)) ** 2 + 1)[:, :, :31]
    return np.concatenate([f[:, :31], f[:, -30:]], 1).reshape(len(img), -1)


def windows(img, start):
    """Organisers' data-driven route: 3 x 3 atom windows centred on the atoms, each standardised."""
    from numpy.lib.stride_tricks import sliding_window_view
    out = []
    for x, (y0, x0) in zip(img, start):
        w = sliding_window_view(x, (12, 12))[(-y0) % 4::4, (-x0) % 4::4][:27, :27].reshape(-1, 144)
        w = w - w.mean(1, keepdims=True)
        out.append(w / (w.std(1, keepdims=True) + 1e-9))
    return np.stack(out)

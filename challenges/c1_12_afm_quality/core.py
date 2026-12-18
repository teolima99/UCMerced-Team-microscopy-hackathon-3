"""Measures on one forward/backward pair, and tools to compare repeated scans. Heights in nm, 2 nm per pixel."""
import numpy as np
from scipy.ndimage import fourier_shift, map_coordinates

PX = 2.0   # nm


def level(z):
    """Remove from every line its offset, slope and bow: they are drift and scanner motion, not silicon."""
    x = np.linspace(-1, 1, z.shape[1])
    q = np.linalg.qr(np.c_[np.ones_like(x), x, x ** 2])[0]
    return z - (z @ q) @ q.T


def move(z, dy, dx):
    return np.fft.ifft2(fourier_shift(np.fft.fft2(z), (dy, dx))).real


def find_shift(a, b, reach):
    """Shift to apply to b so that it falls on a, from the peak of the cross-correlation (sub-pixel by a parabola)."""
    c = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real / (a.std() * b.std() * a.size)
    n, m = c.shape
    ky, kx = np.fft.fftfreq(n, 1 / n), np.fft.fftfreq(m, 1 / m)
    c = np.where((abs(ky)[:, None] <= reach) & (abs(kx)[None] <= reach), c, -np.inf)
    i, j = np.unravel_index(np.argmax(c), c.shape)

    def sub(l, o, r):
        d = l - 2 * o + r
        return 0.5 * (l - r) / d if np.isfinite(d) and d < 0 else 0.0
    return (ky[i] + sub(c[i - 1, j], c[i, j], c[(i + 1) % n, j]), kx[j] + sub(c[i, j - 1], c[i, j], c[i, (j + 1) % m]))


def overlap(a, b, dy, dx, border=4):
    """The common part of a and of b moved by (dy, dx)."""
    b = move(b, dy, dx)
    n, m = a.shape
    y0, y1 = max(0, int(np.ceil(dy))) + border, n + min(0, int(np.floor(dy))) - border
    x0, x1 = max(0, int(np.ceil(dx))) + border, m + min(0, int(np.floor(dx))) - border
    return a[y0:y1, x0:x1], b[y0:y1, x0:x1]


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def undrift(a, b, half=40, step=20, reach=6):
    """b resampled on a: the shift is measured on blocks of lines and changes smoothly (parabola) during the scan."""
    n, m = a.shape
    ys = np.arange(half, n - half + 1, step)
    s = np.array([find_shift(a[y - half:y + half], b[y - half:y + half], reach) for y in ys])
    row = np.arange(n)
    dy, dx = (np.polyval(np.polyfit(ys, s[:, k], 2), row)[:, None] for k in (0, 1))
    yy, xx = np.indices(a.shape)
    return map_coordinates(b, [yy - dy, xx - dx], order=3, mode='nearest')


# Bands in 1/nm. The slow axis is used for the tip because the feedback delay acts only along the fast axis.
COARSE, FINE, ALONG = (0.01, 0.04), (0.07, 0.13), (0.004, 0.03)


def measure(f, b):
    """Numbers for one forward/backward pair of raw topographies.
    noise_nm  part of the height that the two directions do not share, after removing a constant delay per frequency
    sharp     log2 of fine over coarse power shared by the two directions, along the slow axis (higher = sharper)
    lag_nm    distance between the two directions, caused by the delay of the feedback
    detail_nm smallest detail that rises above the noise (shared power = half of the total)
    """
    f, b = level(f), level(b)
    dy, dx = find_shift(f, b, 12)
    f, b = f[8:-8, 12:-12], b[8:-8, 12:-12]
    n, m = f.shape
    w = np.hanning(n)[:, None] * np.hanning(m)[None]
    w /= np.sqrt((w ** 2).mean())
    A, B = (np.fft.fft2((z - z.mean()) * w) / z.size for z in (f, b))
    fy, fx = np.meshgrid(np.fft.fftfreq(n, PX), np.fft.fftfreq(m, PX), indexing='ij')
    power, cross = (abs(A) ** 2 + abs(B) ** 2) / 2, A * np.conj(B)
    cross = cross * np.exp(2j * np.pi * (fx * dx + fy * dy) * PX)   # b moved onto f
    sector = abs(fy) < 0.1
    c = np.where(sector, cross, 0).sum(0)                       # remaining delay of each frequency of the fast axis
    c = np.convolve(np.r_[c[-2:], c, c[:2]], np.ones(5), 'valid')
    shared = (cross * np.exp(-1j * np.angle(c))[None]).real
    along = (abs(fx) >= ALONG[0]) & (abs(fx) < ALONG[1])
    fine, coarse = (shared[along & (abs(fy) >= lo) & (abs(fy) < hi)].mean() for lo, hi in (FINE, COARSE))
    q = np.hypot(fx, fy)
    edges = np.arange(0.005, 0.25, 0.01)
    k = np.digitize(q, edges)
    ok = abs(fx) > ALONG[0]
    coh = np.array([cross.real[ok & (k == i)].sum() / power[ok & (k == i)].sum() for i in range(1, len(edges))])
    mid = (edges[1:] + edges[:-1]) / 2
    low = np.where(coh < 0.5)[0]
    if len(low) == 0:
        cut = mid[-1]
    elif low[0] == 0:
        cut = mid[0]
    else:
        i = low[0]
        cut = mid[i - 1] + (coh[i - 1] - 0.5) / (coh[i - 1] - coh[i]) * (mid[i] - mid[i - 1])
    return dict(noise_nm=float(np.sqrt(max((power - shared).sum(), 0))), sharp=float(np.log2(max(fine, 1e-9) / coarse)),
                lag_nm=float(abs(dx) * PX), detail_nm=float(1 / cut), surface_nm=float(np.sqrt(max(shared.sum(), 0))))


def simple(f, b):
    """Baselines: correlation of the two directions, RMS roughness, power at the highest frequencies."""
    f, b = level(f), level(b)
    a, c = overlap(f, b, *find_shift(f, b, 12))
    p = abs(np.fft.fft2(f)) ** 2 / f.size ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(f.shape[0], PX), np.fft.fftfreq(f.shape[1], PX), indexing='ij')
    return dict(fb_corr=corr(a, c), rms_nm=float(f.std()), floor=float(np.log2(p[np.hypot(fx, fy) > 0.22].mean())))

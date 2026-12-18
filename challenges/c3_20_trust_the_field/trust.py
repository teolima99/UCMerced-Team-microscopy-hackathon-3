"""Phase, error bar and decision from a growing stack of object/reference holograms.

Same Fourier aperture, same two rectangles and same tolerance as the starter kit. What differs from the kit:
  1. frames are summed as complex waves, after removing one phase offset per frame (the kit averages phases);
  2. the error bar comes from the noise measured next to the sideband, carried through the reconstruction to the final
     number (the kit uses the spread of the 4, 8 or 16 repeated numbers);
  3. the repeats are used for something else: to test that nothing moved between frames;
  4. the number of pairs still needed is forecast, and the acquisition ends at once when it is out of reach;
  5. where the image has an area without specimen, a result is accepted only if the same difference is zero there (a long-range field also raises this alarm).
Truth never enters this file."""
import numpy as np
from scipy.stats import chi2, f as fdist, t as tdist

TOL = 0.03          # rad, the kit's tolerance
LOOKS = (4, 8, 16)  # pairs, the kit's schedule
Z = 1.96            # two-sided 95 %
MARGIN = 1.15       # stop early only if the forecast exceeds the budget by this factor (chosen on validation)
P_FLAG = 1e-3       # significance of each stability test
MIN_SNR = 4.0       # smallest wave amplitude / noise between the rectangles for which the linear error formula is used


class Geometry:
    """Everything that depends only on image size, carrier and aperture."""

    def __init__(self, shape=(128, 128), carrier=(0, 28), radius=8, ring=(1.15, 1.65)):
        self.shape, self.carrier, self.radius = shape, carrier, radius
        h, w = shape
        d = np.hypot((np.fft.fftfreq(h) * h)[:, None], (np.fft.fftfreq(w) * w)[None, :])
        self.A = np.where(d <= radius / 2, 1.0, np.where(d < radius, 0.5 * (1 + np.cos(np.pi * (d - radius / 2) / (radius / 2))), 0.0))
        self.ring = (d >= ring[0] * radius) & (d <= ring[1] * radius)      # empty part of the spectrum around the sideband
        self.low = d <= radius / 4                                         # slow modes: drift and charging appear here
        self.inside = d < radius
        g = np.zeros(shape)                                                # the measurement as weights on pixels
        rows = slice(h // 3, 2 * h // 3)
        g[rows, 5 * w // 8:7 * w // 8] = 1
        g[rows, w // 8:3 * w // 8] = -1
        self.g = g / (g > 0).sum()
        self.path = (rows, slice(w // 8, 7 * w // 8))                      # the rectangles and the strip between them
        # variance of the number for a wave of constant amplitude a: S * flat / a^2 (per hologram)
        s2 = np.sin(2 * np.pi * np.fft.fftfreq(h))[:, None] ** 2 + np.sin(2 * np.pi * np.fft.fftfreq(w))[None, :] ** 2
        self.grad_gain = np.sum(self.A ** 2 * s2) / np.sum(self.A ** 2)    # noise power of the gradient (central differences) / of the phase
        self.flat = 0.5 * h * w * np.sum(np.abs(self.A * np.fft.ifft2(self.g)) ** 2)

    def spectrum(self, image):
        """Fourier transform with the sideband moved to the origin."""
        return np.roll(np.fft.fft2(image), (-self.carrier[0], -self.carrier[1]), axis=(0, 1))

    def measure(self, phase):
        return float((self.g * phase).sum())


def pool(D, geo):
    """Sum the spectra of one kind of hologram after removing a phase offset per frame. Returns mean, aligned frames, residuals."""
    n, M = len(D), geo.inside
    G = D[:, M].conj() @ D[:, M].T                      # offsets between all pairs of frames; the diagonal (self-matching) is removed
    np.fill_diagonal(G, 0)
    v = np.linalg.eigh(G)[1][:, -1]
    a = D * np.exp(1j * np.angle(v))[:, None, None]
    for _ in range(2):                                  # refine: each frame against the sum of the OTHERS
        s = a.sum(0)
        a = np.array([x * np.exp(-1j * np.angle(np.vdot((s - x)[M], x[M]))) for x in a])
    mean = a.mean(0)
    power = np.vdot(mean[M], mean[M]).real
    scale = np.array([np.vdot(mean[M], x[M]) / power for x in a])           # dose and contrast may change from frame to frame
    res = a - scale[:, None, None] * mean
    return mean, a, res, n


def analyse(Do, Dr, geo, noise="measured", counts=None):
    """One look at n pairs. Do, Dr: complex (n, H, W) spectra of the object and the reference holograms."""
    h, w = geo.shape
    HW, n = h * w, len(Do)
    waves, var, snr, forecast, flags, single = [], 0.0, np.inf, 0.0, [], np.zeros(n)
    varmap = 0.0
    for name, D in (("object", Do), ("reference", Dr)):
        mean, a, res, _ = pool(D, geo)
        S = np.sum(np.abs(res[:, geo.ring]) ** 2) / ((n - 1) * geo.ring.sum() * HW)     # noise per pixel at the fringe frequency
        S_used = S if noise == "measured" else counts
        W = np.fft.ifft2(geo.A * mean)
        c = geo.A * np.fft.ifft2(geo.g / W)                                # exact linear weight of each Fourier mode in the final number
        v1 = 0.5 * S_used * HW * np.sum(np.abs(c) ** 2)                    # variance for one frame
        var += v1 / n
        sw2 = S_used * np.sum(geo.A ** 2) / HW / n                         # noise power of the pooled wave
        varmap = varmap + sw2 / (2 * np.abs(W) ** 2)
        snr = min(snr, np.abs(W[geo.path]).min() / np.sqrt(sw2))
        amp2 = np.mean(np.abs(W[geo.path]) ** 2) - sw2                     # amplitude^2 without the part made by noise
        forecast += S_used * geo.flat / amp2 if amp2 > 0 else np.inf       # expected variance for one pair
        mi = np.imag(np.sum(c * a, axis=(1, 2)))                           # the number, frame by frame
        single += mi if name == "object" else -mi
        # stability: slow modes against the noise ring (F test), and the frame-to-frame scatter of the number (chi2)
        m = geo.low.sum() - 1
        F = np.sum(np.abs(res[:, geo.low]) ** 2) / ((n - 1) * m * HW) / S
        if fdist.sf(F, 2 * m * (n - 1), 2 * geo.ring.sum() * (n - 1)) < P_FLAG:
            flags.append(name + " moves")
        u = np.arange(n) - (n - 1) / 2                                     # a steady drift: all frames together, over the whole image
        T = np.sum(np.abs(np.tensordot(u, res[:, geo.low], axes=1)) ** 2) / (HW * np.sum(u * u)) / m / S
        if fdist.sf(T, 2 * m, 2 * geo.ring.sum() * (n - 1)) < P_FLAG:
            flags.append(name + " trend")
        if chi2.sf(np.sum((mi - mi.mean()) ** 2) / v1, n - 1) < P_FLAG:
            flags.append(name + " number drifts")
        waves.append(W)
    phase = np.unwrap(np.unwrap(np.angle(waves[0] * np.conj(waves[1])), axis=0), axis=1)
    half = Z * np.sqrt(var)
    if flags:                                                              # not only shot noise: use the repeats and add the trend
        x = np.arange(n) - (n - 1) / 2
        slope = np.sum(x * single) / np.sum(x * x)
        rep = tdist.ppf(1 - 0.05 / (2 * len(LOOKS)), n - 1) * single.std(ddof=1) / np.sqrt(n)
        half = max(half, rep + abs(slope) * (n - 1) / 2)
    return dict(value=geo.measure(phase), half=float(half), snr=float(snr), flags=flags, phase=phase - phase.mean(),
                sigma=np.sqrt(varmap), sigma_grad=np.sqrt(varmap * geo.grad_gain), need=float(min(forecast * (Z / TOL) ** 2, 1e6)))


def decide(r, n, budget=LOOKS[-1], early=True, empty=()):
    """accept / acquire_more / invalid, with the reason. need = pairs forecast to reach the tolerance.
    empty: the same analysis on areas of the object hologram without specimen, where the difference should be zero, apart from fields that reach out of the specimen."""
    if r["half"] <= TOL and r["snr"] >= MIN_SNR:
        if any(abs(e["value"]) > e["half"] for e in empty):
            return "invalid", "not flat where there is no specimen"
        return "accept", "precise enough"
    if n >= budget:
        return "invalid", "unstable" if r["flags"] else "too few electrons or fringes too weak"
    if early and r["flags"] and n >= 8:
        return "invalid", "unstable"
    if early and r["need"] > MARGIN * budget:
        return "invalid", "no usable fringes" if r["need"] > 50 * budget else "out of reach"
    return "acquire_more", ""

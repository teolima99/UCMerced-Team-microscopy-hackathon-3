"""Agreement between a measured height series and the simulated stack of one candidate structure.

The pose (rotation, mirror, shift) and the unknown absolute tip height are fitted for every candidate;
the score is the mean Pearson correlation over the images of the series at the best pose."""
import numpy as np
from scipy import ndimage as ndi


def _z(a):
    a = a - a.mean(axis=(-2, -1), keepdims=True)
    return a / (a.std(axis=(-2, -1), keepdims=True) + 1e-9)


def _rot(stack, deg, mirror):
    s = stack[:, :, ::-1] if mirror else stack
    return ndi.rotate(s, deg, axes=(1, 2), reshape=False, order=1, mode="nearest") if deg else s


def score(meas, dz, cand, step=0.1, free_heights=False, angles=None, drift_px=2):
    """meas [H,n,n], closest image first; dz [H] height of each image above the closest one (Angstrom);
    cand [K,n,n] simulated stack from far to close with spacing `step`.
    free_heights=True: the height of each image is fitted separately (use when dz is not known).
    Returns (score, dict with the fitted pose)."""
    H = meas.shape[0]
    K = cand.shape[0]
    off = np.round(np.asarray(dz) / step).astype(int)            # index distance from the closest image
    half = lambda a: a.reshape(a.shape[0], a.shape[1] // 2, 2, a.shape[2] // 2, 2).mean((2, 4))

    def evaluate(M, S, deg, mirror, closest, final=False):
        n = M.shape[-1]
        FM = np.fft.rfft2(_z(M))
        FS = np.conj(np.fft.rfft2(_z(_rot(S, deg, mirror))))
        if free_heights:
            cc = np.fft.irfft2(FM[:, None] * FS[None], s=(n, n)) / n**2          # [H,K,n,n]
            tot = cc.max(1).mean(0)
            iy, ix = np.unravel_index(tot.argmax(), tot.shape)
            if not final:
                return float(tot[iy, ix]), None
            per = [_window_max(cc[h].max(0), iy, ix, drift_px) for h in range(H)]
            return float(np.mean(per)), dict(heights=cc[:, :, iy, ix].argmax(1).tolist())
        best = (-9.0, None)
        for c in closest:
            cc = np.fft.irfft2(FM * FS[c - off], s=(n, n)) / n**2                 # [H,n,n]
            tot = cc.mean(0)
            iy, ix = np.unravel_index(tot.argmax(), tot.shape)
            val = np.mean([_window_max(cc[h], iy, ix, drift_px) for h in range(H)]) if final else tot[iy, ix]
            if val > best[0]:
                best = (float(val), dict(closest=int(c)))
        return best

    # coarse pass on 2x2-binned images, every 12 degrees, both mirror images; then a fine pass
    Mc, Sc = half(meas), half(cand)
    coarse = np.arange(0, 360, 12) if angles is None else angles
    trials = [(evaluate(Mc, Sc, a, m, range(off.max(), K, 2))[0], a, m) for m in (False, True) for a in coarse]
    _, a0, m0 = max(trials)
    fine = [(evaluate(Mc, Sc, a, m0, range(off.max(), K))[0], a) for a in a0 + np.arange(-6, 7, 2)]
    _, a1 = max(fine)
    val, pose = evaluate(meas, cand, a1, m0, range(off.max(), K), final=True)
    pose.update(angle=float(a1), mirror=bool(m0))
    return val, pose


def _window_max(cc, iy, ix, r):
    n = cc.shape[0]
    ys = (iy + np.arange(-r, r + 1)) % n
    xs = (ix + np.arange(-r, r + 1)) % n
    return cc[np.ix_(ys, xs)].max()


def confidence(scores, temperature):
    """Probability of each candidate, given that one of them is right."""
    s = np.asarray(scores, float) / temperature
    p = np.exp(s - s.max())
    return p / p.sum()

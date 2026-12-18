"""Find defects in a bias series of current maps, follow them through drift and measure their contrast.

1. respond(): at every position, current in a small Gaussian spot minus current beside it ON THE SAME SCAN LINES.
   Jumps between lines (tip changes) and slow ramps cancel. The sign is free: a defect may raise or lower the current.
2. hmm(): the position of the defect group is a hidden variable that moves little from scan to scan. Forward-backward
   gives, for every scan, the probability of each position: also where the defect cannot be seen, with its uncertainty.
3. find(): shift all scans by the track, add up the evidence, and read further defects that move together with the first.
"""
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter, map_coordinates, shift as ndshift

SPOT = 1.0        # nm, standard deviation of the spot
GAP, SIDE = 2.0, 4.0   # the side windows start at GAP * SPOT and are SIDE nm wide
STEP = 0.20       # nm, drift between consecutive scans (standard deviation); largest evidence on data set 1
JUMP, PJUMP = 3.0, 0.02    # nm, probability: rare larger displacement between two scans (same choice)
REACH = 8.0       # nm, the group never moves further than this from where its evidence is strongest
TAU2, ZCAP = 25.0, 6.0     # prior variance of z for a visible defect; above ZCAP the evidence grows only linearly
LIMIT = 8.0       # mean evidence that makes a defect; chosen on data set 1
COMMON = 0.045    # noise shared by the two directions, as a share of the background current (measured on data set 1)


def kernels(px):
    r = np.arange(-int(np.ceil((GAP * SPOT + SIDE) / px)), int(np.ceil((GAP * SPOT + SIDE) / px)) + 1) * px
    g = np.exp(-r**2 / 2 / SPOT**2)
    left = (r >= GAP * SPOT).astype(float)      # convolution flips the kernel: this one looks to the left
    g1 = g / g.sum()
    gain = (g1 * g).sum() * ((g1 * g).sum() - (left * g).sum() / left.sum())
    return g1, left, gain


def respond(im, px):
    """Contrast of a Gaussian spot (same unit as im) and the background beside it, for every position."""
    g, left, gain = kernels(px)
    one = np.ones_like(im)

    def mean(a, k, axis):
        return convolve1d(a, k, axis=axis, mode="constant") / np.maximum(convolve1d(one, k, axis=axis, mode="constant"), 1e-9)

    centre = mean(mean(im, g, 1), g, 0)
    beside = (mean(mean(im, left, 1), g, 0) + mean(mean(im, left[::-1], 1), g, 0)) / 2
    return (centre - beside) / gain, beside


def usable(shape, px):
    """Positions with background on both sides: the whole side windows in wide images, at least 0.3 nm of them in small ones."""
    need = GAP * SPOT + (SIDE if shape[1] * px > 30 else 0.3)
    x = (np.arange(shape[1]) + 0.5) * px
    ok = (x > need) & (x < shape[1] * px - need)
    return np.tile(ok, (shape[0], 1))


def mad(a):
    return 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-12


class Series:
    """Responses of one data set on a coarse grid. maps: dict i_t, i_r in nA; px in nm."""

    def __init__(self, trace, retrace, bias, px, mask=None, zero=0.0):
        trace, retrace = np.asarray(trace), np.asarray(retrace)
        while px < SPOT / 8:                                             # fine scans: average 2 x 2 pixels
            trace, retrace = [a.reshape(len(a), a.shape[1] // 2, 2, a.shape[2] // 2, 2).mean((2, 4)) for a in (trace, retrace)]
            px *= 2
        self.px, self.V, self.n = px, np.asarray(bias), len(bias)
        # grid: about SPOT / 3, but at least one pixel
        self.k = max(1, int(round(SPOT / 3 / px)))
        self.h = self.k * px
        s = slice(self.k // 2, None, self.k)
        both = [[respond(m, px) for m in (a, b)] for a, b in zip(trace, retrace)]
        self.A = np.array([[r[0][s, s] for r in f] for f in both])       # scan, direction, y, x
        self.B = np.array([[r[1][s, s] for r in f] for f in both])
        out = ~usable(trace.shape[1:], px)[s, s]
        self.mask = np.tile(out, (self.n, 1, 1)) if mask is None else mask | out
        # noise: what differs between the two directions (amplifier, slip) and a share of the current that they have in common
        level = np.array([[np.median(self.B[i, d]) - zero for d in (0, 1)] for i in range(self.n)])
        diff = np.array([mad((self.A[i, 0] - self.A[i, 1])[~out]) for i in range(self.n)]) / np.sqrt(2)
        self.diff, self.level = diff, level.mean(1)
        # the scatter over the image includes everything but is too large where one defect fills the image: take the smaller
        spread = np.array([[mad(self.A[i, d][~out]) for d in (0, 1)] for i in range(self.n)])
        spreadboth = np.array([mad(self.A[i].mean(0)[~out]) for i in range(self.n)])
        self.sd = np.minimum(spread, np.sqrt(diff[:, None] ** 2 + (COMMON * level) ** 2))
        self.sdboth = np.minimum(spreadboth, np.sqrt(diff ** 2 / 2 + (COMMON * self.level) ** 2))
        self.m = int(round(3.0 / self.h))                                 # margin: the defect may leave the image

    def z(self, which="both"):
        """Signal to noise of each scan; 'both' averages the two directions."""
        if which in (0, 1):
            return self.A[:, which] / self.sd[:, which, None, None]
        return self.A.mean(1) / self.sdboth[:, None, None]

    def evidence(self, which="both"):
        a = np.abs(self.z(which))
        z2 = np.where(a < ZCAP, a ** 2, 2 * ZCAP * a - ZCAP ** 2)
        e = np.logaddexp(np.log(0.5), np.log(0.5) + z2 / 2 * TAU2 / (1 + TAU2) - 0.5 * np.log(1 + TAU2))
        e[self.mask] = 0
        return np.pad(e, ((0, 0), (self.m, self.m), (self.m, self.m)))


def hmm(series, offsets=((0.0, 0.0),), which="both", anchor=None):
    """Posterior of the position of the first defect. Returns a dict with, for every scan, mean position (nm, y and x),
    its standard deviation, the same without using that scan ('loo'), and the total log evidence."""
    ev = series.evidence(which)
    total = np.zeros_like(ev)
    for oy, ox in offsets:
        sy, sx = int(round(oy / series.h)), int(round(ox / series.h))
        total += shifted(ev, sy, sx)
    h = series.h
    yy, xx = [(np.arange(s) - series.m) * h + (series.k // 2) * series.px for s in ev.shape[1:]]
    near = np.ones(ev.shape[1:])
    if anchor is not None:
        near = (np.hypot(yy[:, None] - anchor[0], xx[None] - anchor[1]) < REACH).astype(float)

    def move(p):
        q = (1 - PJUMP) * gaussian_filter(p, STEP / h, mode="constant") + PJUMP * gaussian_filter(p, JUMP / h, mode="constant")
        return (q + 1e-12 / q.size) * near

    n, shape = series.n, ev.shape[1:]
    like = np.exp(total - total.max(axis=(1, 2), keepdims=True))
    logc = total.max(axis=(1, 2)).copy()
    pred, filt = np.empty_like(ev), np.empty_like(ev)
    p = near / near.sum()
    for i in range(n):
        pred[i] = p if i == 0 else move(filt[i - 1])
        pred[i] /= pred[i].sum()
        f = pred[i] * like[i]
        logc[i] += np.log(f.sum())
        filt[i] = f / f.sum()
    b = np.ones(shape)
    out = {k: np.empty((n, 2)) for k in ("pos", "loo")}
    out.update(sd=np.empty(n), loosd=np.empty(n))
    for i in range(n - 1, -1, -1):
        for key, q in (("pos", filt[i] * b), ("loo", pred[i] * b)):
            q = q / q.sum()
            my, mx = (q.sum(1) * yy).sum(), (q.sum(0) * xx).sum()
            var = (q.sum(1) * (yy - my) ** 2).sum() + (q.sum(0) * (xx - mx) ** 2).sum()
            out[key][i] = my, mx
            out["sd" if key == "pos" else "loosd"][i] = np.sqrt(var / 2)
        b = move(b * like[i])
        b /= b.max()
    out["logev"] = logc.sum()
    return out


def shifted(ev, sy, sx):
    """ev moved so that the value at p + (sy, sx) sits at p; zero evidence outside."""
    out = np.zeros_like(ev)
    ny, nx = ev.shape[1:]
    ys, xs = slice(max(0, sy), min(ny, ny + sy)), slice(max(0, sx), min(nx, nx + sx))
    yd, xd = slice(max(0, -sy), min(ny, ny - sy)), slice(max(0, -sx), min(nx, nx - sx))
    out[:, yd, xd] = ev[:, ys, xs]
    return out


def aligned(series, pos, which="both"):
    """Mean evidence (capped z squared, minus its noise value 1) in the frame that moves with the track."""
    z2 = np.minimum(np.abs(series.z(which)), ZCAP) ** 2 - 1
    ref = pos[0]
    acc, cnt = np.zeros(z2.shape[1:]), np.zeros(z2.shape[1:])
    for i in range(series.n):
        d = -(pos[i] - ref) / series.h
        w = (~series.mask[i]).astype(float)
        acc += ndshift(z2[i] * w, d, order=1, cval=0)
        cnt += ndshift(w, d, order=1, cval=0)
    return np.where(cnt > 0.3 * series.n, acc / np.maximum(cnt, 1), 0)


def peaks(e, series, limit, origin):
    """Greedy list of maxima of the aligned evidence: offset from origin (nm) and evidence. Around each one the zone that
    the side windows can disturb (14 nm along the line, 12 nm across) is closed, so close neighbours are not separated."""
    e = e.copy()
    h, o = series.h, (series.k // 2) * series.px
    y, x = np.arange(e.shape[0]) * h + o, np.arange(e.shape[1]) * h + o
    out = []
    while e.max() > limit:
        j, i = np.unravel_index(e.argmax(), e.shape)
        out.append((y[j] - origin[0], x[i] - origin[1], float(e[j, i])))
        e[np.ix_(np.abs(y - y[j]) < 12, np.abs(x - x[i]) < 14)] = -1
    return out


def find(series, limit=LIMIT, which="both", rounds=3):
    """Offsets (nm, relative to the strongest defect, with their evidence) of all defects, the track of the strongest one,
    the aligned evidence map."""
    e = aligned(series, np.zeros((series.n, 2)), which)                   # no drift correction yet
    first = peaks(e, series, 0, (0, 0))[:1]
    if not first:
        return [], None, e
    anchor, offsets = first[0][:2], [(0.0, 0.0)]
    for _ in range(rounds):
        track = hmm(series, offsets, which, anchor)
        e = aligned(series, track["pos"], which)
        found = peaks(e, series, limit, track["pos"][0])
        if not found:
            return [], track, e
        near = min(found, key=lambda f: f[0] ** 2 + f[1] ** 2)
        found = [near] + [f for f in found if f is not near]
        offsets = [(f[0] - near[0], f[1] - near[1]) for f in found]
    return [(a, b, f[2]) for (a, b), f in zip(offsets, found)], track, e


def sample(stack, series, pos):
    """Value of a coarse map stack (scan, y, x) at positions in nm (nan outside the image)."""
    c = (np.asarray(pos) - (series.k // 2) * series.px) / series.h
    return np.array([map_coordinates(stack[i], c[i][:, None], order=1, cval=np.nan)[0] for i in range(len(stack))])


def centre(im, px, guess, radius=4.5, search=3.0):
    """Centre of a round feature from its symmetry alone, so that spots, dips and rings are treated alike: the point around
    which the current depends most purely on the distance. Line offsets are removed with the pixels further than radius + 1 nm
    on the same line. Returns (y, x) in nm and the share of the variance that a round shape explains."""
    from scipy.optimize import minimize
    ny, nx = im.shape
    y, x = np.mgrid[0:ny, 0:nx] * px + px / 2
    keep = np.abs(y[:, 0] - guess[0]) < radius + search
    if keep.sum() < 8:
        return np.full(2, np.nan), 0.0
    im, y, x = im[keep], y[keep], x[keep]
    far = np.abs(x - guess[1]) > radius + 1
    far &= np.abs(x - guess[1]) < radius + 9
    base = np.array([np.median(l[f]) if f.sum() > 8 else np.nan for l, f in zip(im, far)]) if far.any(1).all() else np.median(im, 1)
    im = im - base[:, None]

    def cost(c):
        d = np.hypot(y - c[0], x - c[1])
        use = d < radius
        if use.sum() < 60:
            return 1.0
        k = np.minimum((d[use] / radius * 12).astype(int), 11)
        v = im[use]
        n = np.bincount(k, minlength=12)
        m = np.bincount(k, v, minlength=12) / np.maximum(n, 1)
        return ((v - m[k]) ** 2).mean() / v.var()

    grid = [(cost((guess[0] + a, guess[1] + b)), a, b) for a in np.arange(-search, search + .1, .5) for b in np.arange(-search, search + .1, .5)]
    _, a, b = min(grid)
    best = minimize(cost, (guess[0] + a, guess[1] + b), method="Nelder-Mead", options=dict(xatol=.02, fatol=1e-5, initial_simplex=[(guess[0] + a, guess[1] + b), (guess[0] + a + .4, guess[1] + b), (guess[0] + a, guess[1] + b + .4)]))
    return best.x, 1 - best.fun

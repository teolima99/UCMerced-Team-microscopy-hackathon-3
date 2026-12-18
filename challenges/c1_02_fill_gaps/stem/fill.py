"""Ways to fill a partly scanned image. Every function takes y (image, any value where not measured), m (True = measured)
and returns the filled image; the Gaussian process also returns its uncertainty and possible images.
The same functions clean a full noisy scan when m is True everywhere."""
import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ simple fills along the slow direction
def linear(y, m, px=None):
    i = np.arange(len(y))
    return np.stack([np.interp(i, i[c], v[c]) if c.any() else v * 0 for v, c in zip(y.T, m.T)], 1)


def cubic(y, m, px=None):
    i = np.arange(len(y))
    out = linear(y, m)
    for k, (v, c) in enumerate(zip(y.T, m.T)):
        if c.sum() > 3:
            j = i[c]
            s = slice(j[0], j[-1] + 1)
            out[s, k] = CubicSpline(j, v[c])(i[s])
    return out


def biharmonic(y, m, px=None):
    """Smoothest surface through the measured pixels, by conjugate gradients on |laplacian|^2 (several scales as start)."""
    M = torch.tensor(~m, device=DEV, dtype=torch.float64)
    x0 = torch.tensor(linear(y, m), device=DEV, dtype=torch.float64)
    K = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=DEV, dtype=torch.float64)[None, None]
    F = torch.nn.functional
    lap = lambda u: F.conv2d(F.pad(u[None, None], (1, 1, 1, 1), mode="replicate"), K)
    A = lambda u: torch.autograd.functional.vjp(lap, u, lap(u))[1]
    r = -A(x0) * M
    p, d, rs = r.clone(), torch.zeros_like(x0), (r * r).sum()
    for _ in range(600):
        q = A(p) * M
        al = rs / (p * q).sum().clamp(min=1e-30)
        d += al * p
        r -= al * q
        rn = (r * r).sum()
        if rn < 1e-10 * M.sum():
            break
        p, rs = r + rn / rs * p, rn
    return (x0 + d).cpu().numpy()


def gauss(y, m, px, width=40):
    """Blur that ignores the missing pixels; on a full scan, the plain blur. Width in pm."""
    s = width / px
    return ndi.gaussian_filter(np.where(m, y, 0), s) / np.maximum(ndi.gaussian_filter(m.astype(float), s), 1e-9)


# ------------------------------------------------------------------ dictionary learning (the family used in sparse STEM)
def dictionary(y, m, px, patch=12, atoms=256, keep=3, rounds=12, stride=2, seed=0):
    """Small patches as sums of at most `keep` learned patterns, learned from this image alone (as BPFA in Kovarik 2016 and
    Nicholls 2021, here with orthogonal matching pursuit on the measured pixels instead of the Bayesian sampling)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    n = y.shape[0]
    x = torch.tensor(np.where(m, y, 0), device=DEV, dtype=torch.float32)
    w = torch.tensor(m, device=DEV, dtype=torch.float32)
    un = lambda im, st: torch.nn.functional.unfold(im[None, None], patch, stride=st)[0].T
    c = torch.arange(patch, device=DEV)
    f = torch.cos(np.pi * (c[:, None] + .5) * torch.arange(int(atoms ** .5), device=DEV)[None] / int(atoms ** .5)).T
    D = torch.einsum("ai,bj->abij", f, f).reshape(-1, patch * patch)
    D = D / D.norm(dim=1, keepdim=True)

    def code(Y, W, mean):
        R = (Y - mean) * W
        N = (W @ (D ** 2).T).clamp(min=1e-3)
        S = torch.zeros(len(Y), 0, dtype=torch.long, device=DEV)
        for k in range(keep):
            c = (R @ D.T) ** 2 / N
            if S.shape[1]:
                c.scatter_(1, S, -1)
            S = torch.cat([S, c.argmax(1, keepdim=True)], 1)
            B = D[S] * W[:, None]
            G = B @ B.transpose(1, 2) + 1e-2 * torch.eye(k + 1, device=DEV)
            a = torch.linalg.solve(G, (B @ ((Y - mean) * W)[..., None]))[..., 0]
            R = (Y - mean) * W - torch.einsum("pk,pki->pi", a, B)
        return S, a, R

    avg = lambda Y, W: (Y * W).sum(1, keepdim=True) / W.sum(1, keepdim=True).clamp(min=1)
    Y, W = un(x, 1), un(w, 1)
    for _ in range(rounds):
        i = torch.randperm(len(Y), device=DEV, generator=g)[:20000]
        S, a, R = code(Y[i], W[i], avg(Y[i], W[i]))
        C = torch.zeros(len(i), atoms, device=DEV).scatter_(1, S, a)
        num = C.T @ R                                              # one step of weighted least squares per pattern
        den = (C ** 2).T @ W[i] + 1e-2
        D = D + num / den * .7
        dead = (C != 0).sum(0) < 5
        if dead.any():
            D[dead] = torch.randn(int(dead.sum()), patch * patch, device=DEV, generator=g)
        D = D / D.norm(dim=1, keepdim=True)
    Y, W = un(x, stride), un(w, stride)
    P = []
    for i in range(0, len(Y), 20000):
        mu = avg(Y[i:i + 20000], W[i:i + 20000])
        S, a, _ = code(Y[i:i + 20000], W[i:i + 20000], mu)
        P.append(torch.einsum("pk,pki->pi", a, D[S]) + mu)
    fold = lambda p: torch.nn.functional.fold(p.T[None], (n, n), patch, stride=stride)[0, 0]
    P = torch.cat(P)
    return (fold(P) / fold(torch.ones_like(P)).clamp(min=1)).cpu().numpy().astype(float)


def fourier(y, m, px, rounds=200, end=.15, pad=32):
    """The usual simple fill for periodic pictures: go back and forth between the picture (measured pixels are put back) and its
    frequencies (shrunk by a limit that falls step by step down to `end` times the noise)."""
    n = y.shape[0]
    N = n + pad
    back = gauss(y, m, px, 250)
    back = np.where(np.isfinite(back), back, 0)
    Y, M = np.zeros((N, N)), np.zeros((N, N), bool)
    Y[:n, :n], M[:n, :n] = np.where(m, y - back, 0), m
    two = m[:, 1:] & m[:, :-1]                                 # noise from the difference of neighbouring measured pixels
    s = np.median(np.abs(np.diff(Y[:n, :n], axis=1)[two])) / .6745 / 2 ** .5 if two.sum() > 100 else Y[M].std() * .7
    x = Y.copy()
    for t in np.geomspace(np.abs(np.fft.rfft2(Y)).max(), max(end * s * N * np.sqrt(M.mean()), 1e-9), rounds):
        F = np.fft.rfft2(x)
        z = np.fft.irfft2(F * np.clip(1 - t / np.maximum(np.abs(F), 1e-12), 0, None), (N, N))
        x = np.where(M, Y, z)
    return back + z[:n, :n]


# ------------------------------------------------------------------ Gaussian process that learns the lattice from the measured pixels
def lattice_gp(y, m, px, win=512, rounds=15, corr=70, prior=1., draws=0, seed=0, pad=32, noise=None):
    """Every window of the image is a random pattern with its own power spectrum, as crystals are: sharp peaks on a smooth ground.
    The spectrum is unknown; it is learned from the measured pixels alone (expectation-maximisation: fill, read the spectrum of
    the possible fills, fill again). `prior` pulls the spectrum towards its own local average, against false peaks made by noise.
    No other image is used. Returns image, standard deviation, possible images."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    n, N = y.shape[0], win + pad
    back = gauss(y, m, px, 250)
    back = np.where(np.isfinite(back), back, 0)
    st = sorted({*range(0, n - win + 1, win // 2), n - win})
    at = [(i, j) for i in st for j in st]
    Y = torch.zeros(len(at), 1, N, N, device=DEV)
    M = torch.zeros_like(Y)
    for k, (i, j) in enumerate(at):
        s = np.s_[i:i + win, j:j + win]
        Y[k, 0, :win, :win] = torch.tensor(np.where(m, y - back, 0)[s])
        M[k, 0, :win, :win] = torch.tensor(m[s].astype(np.float32))
    cnt = M.sum((1, 2, 3), keepdim=True)
    var = (Y ** 2).sum((1, 2, 3), keepdim=True) / cnt
    kk = torch.hypot(*torch.meshgrid(torch.fft.fftfreq(N), torch.fft.rfftfreq(N), indexing="ij")).to(DEV) / px
    S = torch.exp(-2 * (np.pi * kk * corr) ** 2)
    W = torch.full((N // 2 + 1,), 2., device=DEV); W[0] = 1; W[-1] = 1 if N % 2 == 0 else 2
    S = S / (S * W).sum() * N * N * var * .8                       # mean over all frequencies = variance of the pattern
    s2 = var * .2
    F, I = torch.fft.rfft2, lambda z: torch.fft.irfft2(z, (N, N))

    def solve(r, a, tol, it):
        """(M S M + s2) a = r by conjugate gradients, preconditioned with the answer for a full scan of the same density."""
        K = lambda u: M * I(S * F(M * u)) + s2 * u
        rho = cnt / win ** 2
        P = lambda u: M * I(F(u) / (rho * S + s2))
        q = r - K(a)
        z = P(q)
        p, rz = z.clone(), (q * z).sum((2, 3), keepdim=True)
        stop = tol ** 2 * (r * r).sum((2, 3), keepdim=True)
        for _ in range(it):
            Kp = K(p)
            pk = (p * Kp).sum((2, 3), keepdim=True)
            go = ((q * q).sum((2, 3), keepdim=True) > stop) & (pk > 0)   # finished ones stop, or rounding errors blow them up
            if not go.any():
                break
            al = torch.where(go, rz / pk.clamp(min=1e-20), 0.)
            a, q = a + al * p, q - al * Kp
            z = P(q)
            rn = (q * z).sum((2, 3), keepdim=True)
            p, rz = torch.where(go, z + rn / rz.clamp(min=1e-20) * p, 0.), rn
        left.append(float(((q * q).sum((2, 3), keepdim=True) / stop).max() ** .5 * tol))
        return a

    def fill(nd, tol, it, a, e1, e2):
        pri = I(S.sqrt() * F(e1[:, :nd]))
        r = torch.cat([Y, M * (Y - pri - s2.sqrt() * e2[:, :nd])], 1)
        a = solve(r, a if a is not None else torch.zeros_like(r), tol, it)
        f = I(S * F(M * a))
        return f[:, :1], f[:, 1:] + pri, a

    b = torch.exp(-.5 * (torch.arange(-8, 9, device=DEV) / 3.) ** 2)
    b = b / b.sum()

    def smooth(z):                                             # average over the neighbouring frequencies (width 3)
        z = torch.cat([z[:, :, -8:], z, z[:, :, :8]], 2)
        z = torch.nn.functional.conv2d(z, b[None, None, :, None])
        z = torch.cat([torch.roll(z.flip(2, 3), 1, 2)[..., -9:-1], z, z[..., -8:]], 3)
        return torch.nn.functional.conv2d(z, b[None, None, None, :])

    left = []                                                  # relative rest of the solver, to check that it has finished
    nd = 4
    e1, e2 = (torch.randn(len(at), nd, N, N, device=DEV, generator=g) for _ in range(2))
    a = None
    for r in range(rounds):
        mu, smp, a = fill(nd, 1e-2, 150, a, e1, e2)
        S = (F(smp).abs() ** 2).mean(1, keepdim=True) / N ** 2
        if prior:
            S = (S + prior * smooth(S)) / (1 + prior)
        s2 = ((M * (Y - smp)) ** 2).sum((1, 2, 3), keepdim=True) / (cnt * nd)
        s2 = s2.clamp(min=1e-5)
    nd = max(draws, 16)
    e1, e2 = (torch.randn(len(at), nd, N, N, device=DEV, generator=g) for _ in range(2))
    mu, smp, _ = fill(nd, 3e-3, 300, None, e1, e2)
    h = np.hanning(win + 2)[1:-1]
    T = np.outer(h, h) + 1e-6
    tot, A, V, NS = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    Q = np.zeros((draws, n, n))
    mu, sd2 = mu[:, 0].cpu().numpy(), ((smp - mu) ** 2).mean(1).cpu().numpy()
    smp, s2 = smp.cpu().numpy(), s2.flatten().cpu().numpy()
    for k, (i, j) in enumerate(at):
        s = np.s_[i:i + win, j:j + win]
        tot[s] += T; A[s] += T * mu[k, :win, :win]; V[s] += T * sd2[k, :win, :win]; NS[s] += T * s2[k]
        for q in range(draws):
            Q[q][s] += T * smp[k, q, :win, :win]
    return dict(image=back + A / tot, sd=np.sqrt(V / tot), noise=np.sqrt(NS / tot), draws=back + Q / tot, rest=max(left))


# ------------------------------------------------------------------ the network of the SICM part, not retrained
def sicm_net(y, m, px=None, _c={}):
    import os, sys
    up = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    if not _c:
        sys.path.insert(0, up)
        import common
        ms = []
        for s in (0, 1):
            w = torch.load(f"{up}/weights/model_s{s}.pt", map_location=DEV, weights_only=False)
            net = common.UNet(w["width"]).to(DEV); net.load_state_dict({k: v.float() for k, v in w["sd"].items()}); ms.append(net)
        _c.update(m=ms, f=common.predict)
    x = np.where(m, y, 0).astype(np.float32)
    return np.mean([_c["f"](k, x, m, dev=DEV)[0] for k in _c["m"]], 0)

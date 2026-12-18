"""All columns of an image fitted together. Image = background + one blurred spot per column + one offset and one sideways shift per scan line.
The spot of each kind of column is a free, round profile (sum of Gaussians of fixed widths), measured on the image itself: no training, no shape taken
from a simulation. Because neighbours are in the model, their tails do not pull a column; because every scan line crosses many columns, its jitter can be
told apart from the positions. Columns just outside the frame are added by repeating the crystal, only for their tails."""
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter, gaussian_laplace, maximum_filter
from scipy.optimize import nnls
from scipy.spatial import cKDTree
S = np.array([2.6, 3.6, 5., 7., 10., 14.5]); R = 30


def peaks(I, s=3.6, d=6, share=.22):
    """Spots and shoulders: maxima of the sharpened image (minus the Laplacian of a Gaussian), so that a weak column next to a bright one is seen."""
    J = -gaussian_laplace(np.pad(I, 20, mode="reflect"), s)[20:-20, 20:-20]; m = J == maximum_filter(J, 2 * d + 1); q = np.argwhere(m); z = J[m]
    e = gaussian_laplace(np.random.default_rng(0).normal(size=I.shape), s).std() * np.std(np.diff(I, axis=1)) / 2 ** .5; k = z > max(3.5 * e, share * np.percentile(z[z > 3.5 * e], 85)); return q[k][:, ::-1].astype(float)


def lattice(p, g):
    """Two shortest translations that carry columns onto columns of the same kind."""
    c = p - p.mean(0); o = np.argsort((c ** 2).sum(1))[:12]; t = cKDTree(p); C = np.concatenate([p[g == g[i]] - p[i] for i in o]); r = np.linalg.norm(C, axis=1); C = C[(r > 20) & (r < 125)]; out = []
    for v in C:
        q = p + v; k = ((q > 4) & (q < 251)).all(1)
        if k.sum() < 12: continue
        d, j = t.query(q[k]); s = np.mean((d < 2.5) & (g[j] == g[k])); out.append((s, v))
    best = max(s for s, _ in out); V = np.array([v for s, v in out if s > best - .12]); V = V[np.argsort(np.linalg.norm(V, axis=1))]; a = V[0]; x = np.abs(a[0] * V[:, 1] - a[1] * V[:, 0]) / np.linalg.norm(a) / np.linalg.norm(V, axis=1); b = V[x > .4][0]
    for _ in range(3):
        W = []
        for v in (a, b): d, j = t.query(p + v); k = d < 2.5; W.append(np.median(p[j[k]] - p[k], 0))
        a, b = W
    return a, b, best


def patches(x, y, n):
    """Pixel index, offsets for every column: arrays (columns, (2R+1)^2) and mask inside the frame."""
    o = np.arange(-R, R + 1); cx, cy = np.round(x).astype(int), np.round(y).astype(int); X, Y = cx[:, None, None] + o[None, None], cy[:, None, None] + o[None, :, None]; X, Y = np.broadcast_arrays(X, Y); ok = (X >= 0) & (X < n) & (Y >= 0) & (Y < n); return X, Y, ok


def kinds(amp, p):
    """Two groups by brightness: In (1) and Se (0)."""
    c = np.percentile(amp, [20, 80]).astype(float)
    for _ in range(20): g = np.abs(amp - c[1]) < np.abs(amp - c[0]); c = np.array([np.median(amp[~g]), np.median(amp[g])])
    return g.astype(int)


def middle(P, G):
    """Se columns with In on both sides (middle of a layer) get 2, the outer Se stay 0, In 1. The middle one is as bright but has other neighbours."""
    t = G.copy(); se, ins = np.flatnonzero(G == 0), P[G == 1]
    if len(ins) < 8 or len(se) < 8: return t
    d, j = cKDTree(ins).query(P[se], k=min(6, len(ins))); near = np.median(d[:, 0]); v = ins[j] - P[se][:, None]; w = (d < 1.45 * near) / np.maximum(d, 1e-9); s = np.linalg.norm((v * w[..., None]).sum(1), axis=1) / np.maximum((w * d).sum(1), 1e-9)
    n = (d < 1.45 * near).sum(1); t[se[(s < .35) & (n >= 2)]] = 2; return t


def design(p, g):
    """Which place of the repeating cell every column sits on: matrix with the two cell numbers and one indicator per place, so that p = X @ (u, v, places)."""
    u, v, score = lattice(p, g); V = np.array([u, v]); f = np.linalg.solve(V.T, (p - p[0]).T).T; lab = -np.ones(len(p), int); n = np.zeros((len(p), 2)); k = 0; c0 = np.argsort(((p - p.mean(0)) ** 2).sum(1))
    for i in c0:      # from the centre outwards; a column with no place yet opens a new one
        if lab[i] >= 0: continue
        d = f - f[i]; m = np.round(d); o = (np.linalg.norm((d - m) @ V, axis=1) < 4.5) & (lab < 0) & (g == g[i]); lab[o] = k; n[o] = m[o]; k += 1
    X = np.zeros((len(p), 2 + k)); X[:, :2] = n; X[np.arange(len(p)), 2 + lab] = 1; return X


def toward(p, X, var, tau2, nu=4.):
    """Crystal positions for these columns, how loosely each column is tied to them, and the new spread. A column that really sits elsewhere frees itself (Student)."""
    w = np.ones(len(p)); tau2 = max(tau2, 4e-4)
    for _ in range(10): B = X * w[:, None]; m = X @ np.linalg.lstsq(B.T @ X + 1e-9 * np.eye(X.shape[1]), B.T @ p, rcond=None)[0]; d2 = ((p - m) ** 2).sum(1) + var.sum(1); w = (nu + 2) / (nu + d2 / tau2); tau2 = max((w * d2).sum() / 2 / len(p), 4e-4)
    return m, w / tau2, tau2


def fit(I, rounds=14, lines=True, p0=None, full=False, three=False, crystal=False):
    n = I.shape[0]; p = peaks(I) if p0 is None else np.array(p0, float); J = gaussian_filter(I, 2.); amp = J[np.clip(p[:, 1].round().astype(int), 0, n-1), np.clip(p[:, 0].round().astype(int), 0, n-1)] - np.percentile(J, 5); g = kinds(amp, p)
    K = 3 if three else 2; W = np.ones((K, len(S))) * np.array([0, 0, 1., 0, 0, 0]); a = amp / 1.; sh, of = np.zeros(n), np.zeros(n); sj, so = .25, .01; ghost = np.zeros((0, 2)); gg = np.zeros(0, int); bg = np.percentile(J, 5); X0, tau2 = None, .1; rounds += 10 * crystal; wt = np.ones(n * n); e2 = np.var(np.diff(I, axis=1)) / 2
    for it in range(rounds):
        if it in (3, 7):      # columns missed or outside the frame, from the crystal's own repetition
            try:
                u, v, _ = lattice(p, g); c = np.concatenate([p + s * u + t * v for s in (-1, 0, 1) for t in (-1, 0, 1)]); cg = np.tile(g, 9); k = ((c > -22) & (c < n + 21)).all(1); c, cg = c[k], cg[k]; keep = []; T = cKDTree(p); d, _ = T.query(c); o = np.flatnonzero(d > 7)
                while len(o): q = np.linalg.norm(c[o] - c[o[0]], axis=1) < 7; keep.append((np.median(c[o[q]], 0), int(round(cg[o[q]].mean())), q.sum())); o = o[~q]
                inside = [q for q in keep if (q[0] > -.5).all() and (q[0] < n - .5).all() and q[2] >= 2]; outside = [q for q in keep if not ((q[0] > -.5).all() and (q[0] < n - .5).all())]
                if inside: p = np.concatenate([p, [q[0] for q in inside]]); g2 = np.array([q[1] for q in inside]); a = np.concatenate([a, [np.median(a[g == h]) for h in g2]]); g = np.concatenate([g, g2])
                ghost = np.array([q[0] for q in outside]).reshape(-1, 2); gg = np.array([q[1] for q in outside], int)
            except (ValueError, IndexError): pass
        P = np.concatenate([p, ghost]); G = np.concatenate([g, gg]); A = np.concatenate([a, [np.median(a[g == h]) for h in gg]]); T3 = middle(P, G) if three and it > 3 else G; tp = T3[:len(p)]; X, Y, ok = patches(P[:, 0], P[:, 1], n); idx = (Y * n + X)
        dx = X - P[:, 0, None, None] - sh[np.clip(Y, 0, n - 1)]; dy = Y - P[:, 1, None, None]; r2 = dx ** 2 + dy ** 2; E = np.exp(-r2[None] / 2 / S[:, None, None, None] ** 2)
        B = np.stack([np.bincount(idx[T3 == h][ok[T3 == h]], (A[T3 == h, None, None] * E[k][T3 == h])[ok[T3 == h]], n * n) for h in range(K) for k in range(len(S))] + [np.ones(n * n)], 1); w = np.sqrt(wt)
        y = (I - of[:, None]).ravel(); lo = min(0, y.min()) - 1; c, _ = nnls(B.T @ (B * wt[:, None]) + 1e-6 * np.eye(B.shape[1]), B.T @ (wt * (y - lo))); W = c[:-1].reshape(K, -1); bg = c[-1] + lo
        q = W.sum(1); a *= q[tp]; A *= q[T3]; W = W / np.maximum(q[:, None], 1e-9)
        Z = np.einsum("kcij,ck->cij", E, W[T3]); D = np.einsum("kcij,ck->cij", E, W[T3] / S ** 2); model = bg + of[:, None] + np.bincount(idx[ok], (A[:, None, None] * Z)[ok], n * n).reshape(n, n); res = (I - model).ravel()
        m = len(p); u = ok[:m]; i3 = idx[:m][u]; col = np.broadcast_to(np.arange(m)[:, None, None], u.shape)[u]; AD = (A[:, None, None] * D); gx, gy = (AD * dx)[:m][u], (AD * dy)[:m][u]
        slope = np.bincount(idx[ok], (AD * dx)[ok], n * n); rows = np.repeat(np.arange(n), n); F = [sp.csr_matrix((v, (i3, col + k * m)), (n * n, 3 * m)) for k, v in ((0, gx), (1, gy), (2, Z[:m][u]))]; H = F[0] + F[1] + F[2]
        var = np.maximum(np.polyval(np.polyfit(model.ravel(), res ** 2, 1), model.ravel()), .2 * np.mean(res ** 2)) if it > 2 else np.full(n * n, np.mean(res ** 2)); z = gaussian_filter((res / np.sqrt(var)).reshape(n, n), 2.); infl = max(1., float(z.var()) * 16 * np.pi); wt = 1 / var / infl      # leftovers that are smooth over pixels (wrong spot shape) count as many times fewer pixels
        if lines: H = sp.hstack([H, sp.csr_matrix((slope, (np.arange(n * n), rows)), (n * n, n)), sp.csr_matrix((np.ones(n * n), (np.arange(n * n), rows)), (n * n, n))]).tocsr()
        N = (H.T @ H.multiply(wt[:, None]).tocsr()).toarray(); b = H.T @ (wt * res); pr = np.zeros(len(b)); pr[:2 * m] = 1e-4; pr[2*m:3*m] = 1e-6 / np.median(a) ** 2
        if crystal and it >= 10:
            try:
                if X0 is None or len(X0) != m: X0 = design(p, g)
                mu, tie, tau2 = toward(p, X0, np.diag(C)[:2*m].reshape(2, m).T, tau2); pr[:2*m] += np.tile(tie, 2); b[:2*m] -= np.tile(tie, 2) * (p - mu).T.ravel()
            except (ValueError, IndexError): pass
        if lines: pr[3*m:3*m+n] = 1 / sj ** 2; pr[3*m+n:] = 1 / so ** 2; b[3*m:3*m+n] -= sh / sj ** 2; b[3*m+n:] -= of / so ** 2
        N[np.arange(len(b)), np.arange(len(b))] += pr; C = np.linalg.inv(N); s = C @ b; p = p + np.clip(np.stack([s[:m], s[m:2*m]], 1), -2, 2); a = np.maximum(a + s[2*m:3*m], .02 * np.median(a))
        if lines:
            sh += np.clip(s[3*m:3*m+n], -.6, .6); of += s[3*m+n:]; v = np.diag(C); q = np.diff(sh); sj = float(np.clip(np.sqrt(np.mean(q ** 2 + v[3*m:3*m+n-1] + v[3*m+1:3*m+n] - 2 * C[np.arange(3*m, 3*m+n-1), np.arange(3*m+1, 3*m+n)]) / 2), .01, .8))      # jitter is white: line-to-line differences measure it, slow drifts of the shifts do not count
            so = float(np.clip(np.sqrt(np.mean(of ** 2 + v[3*m+n:])), 1e-4, .3))
        if it in (2, 5):      # what is left unexplained and looks like a column is added
            J = gaussian_filter(res.reshape(n, n), 4.); q = np.argwhere((J == maximum_filter(J, 13)) & (J > .25 * np.median(a[g == 0]) * .5))[:, ::-1].astype(float); q = q[cKDTree(p).query(q)[0] > 8] if len(q) else q
            if len(q): p = np.concatenate([p, q]); a = np.concatenate([a, np.full(len(q), .6 * np.median(a[g == 0]))]); g = np.concatenate([g, np.zeros(len(q), int)])
        if it in (2, 4, 6, 9): g = kinds(a, p); good = a > .25 * np.median(a[g == 0]); p, a, g = p[good], a[good], g[good]
        if it in (6, 9) and three:      # a spot squeezed between two columns, where the crystal repeats nothing, is noise
            try: X1 = design(p, g); cnt = X1[:, 2:].sum(0)[X1[:, 2:].argmax(1)]; d = cKDTree(p).query(p, k=2)[0][:, 1]; good = ~((cnt < .25 * np.median(cnt)) & (d < .75 * np.median(d))); p, a, g = p[good], a[good], g[good]
            except (ValueError, IndexError): pass
    k = ((p > -.5) & (p < n - .5)).all(1); e = np.sqrt(np.maximum(np.diag(C)[:2*m].reshape(2, m).T, 0)); out = dict(p=p[k], a=a[k], g=g[k], err=e[k], jitter=sj, line=so, tau=float(np.sqrt(tau2)), places=0 if X0 is None else X0.shape[1] - 2, noise=float(np.sqrt(np.mean(res ** 2))), t=T3[:len(k)][k] if len(T3) >= len(k) else g[k])
    return dict(out, model=model, shift=sh, W=W, bg=bg, offset=of, res=res.reshape(n, n), var=var.reshape(n, n)) if full else out

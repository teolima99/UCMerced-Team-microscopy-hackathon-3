"""Conditional logit (softmax over the 20 candidates) with L2 penalty, forward feature selection, block cross-validation."""
import numpy as np
from scipy.optimize import minimize

def fit(X, y, lam=1.0, mask=None, valid=None):
    """X [n,20,F], y [n]. Returns weights [F] (zero outside mask). valid [n] bool: steps whose history features exist."""
    n, K, F = X.shape
    mask = np.arange(F) if mask is None else np.asarray(mask, dtype=int)
    if len(mask) == 0: return np.zeros(F)          # no property helped: all candidates equally likely
    Xm = X[:, :, mask]
    def nll(w):
        s = Xm @ w
        s = s - s.max(1, keepdims=True)
        lse = np.log(np.exp(s).sum(1))
        p = np.exp(s - lse[:, None])
        val = -(s[np.arange(n), y] - lse).sum() + lam * (w @ w)
        g = -(Xm[np.arange(n), y] - np.einsum("nk,nkf->nf", p, Xm)).sum(0) + 2 * lam * w
        return val, g
    r = minimize(nll, np.zeros(len(mask)), jac=True, method="L-BFGS-B")
    w = np.zeros(F); w[mask] = r.x
    return w

def probs(X, w):
    s = X @ w; s = s - s.max(1, keepdims=True); e = np.exp(s)
    return e / e.sum(1, keepdims=True)

def blocks(n, k):
    e = np.linspace(0, n, k + 1).astype(int)
    return [np.arange(e[i], e[i + 1]) for i in range(k)]

def loglik(X, y, w):
    return np.log(probs(X, w)[np.arange(len(y)), y] + 1e-12).mean()

def forward_select(X, y, lams=(0.3, 3.0), max_feat=4, inner=4, min_gain=0.01):
    """Greedy forward selection by inner block-CV log-likelihood; returns (mask, lam). Stops when the gain < min_gain nats/step."""
    n, K, F = X.shape; folds = blocks(n, inner)
    def cv(mask, lam):
        tot = 0
        for te in folds:
            tr = np.setdiff1d(np.arange(n), te)
            w = fit(X[tr], y[tr], lam, mask)
            tot += loglik(X[te], y[te], w) * len(te)
        return tot / n
    best = {lam: [] for lam in lams}; out = None
    for lam in lams:
        mask, cur = [], -np.log(K)
        while len(mask) < max_feat:
            cands = [(cv(mask + [f], lam), f) for f in range(F) if f not in mask]
            sc, f = max(cands)
            if sc - cur < min_gain: break
            mask.append(f); cur = sc
        best[lam] = (cur, mask)
    lam = max(best, key=lambda l: best[l][0])
    return best[lam][1], lam

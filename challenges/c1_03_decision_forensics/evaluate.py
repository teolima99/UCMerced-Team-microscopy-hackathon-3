import numpy as np
from model import fit, probs, blocks, forward_select, loglik
from features import ALL

def one_hot_pos(n):
    return np.broadcast_to(np.eye(20), (n, 20, 20)).copy()

def single_rule(Xtr, ytr, Xte, hist_ok_tr):
    best = (-1, 0, 1)
    for f in range(Xtr.shape[2]):
        for sg in (1, -1):
            a = (np.argmax(sg * Xtr[:, :, f], 1) == ytr)[hist_ok_tr].mean()
            if a > best[0]: best = (a, f, sg)
    _, f, sg = best
    s = sg * Xte[:, :, f]
    p = 0.5 ** (np.argsort(np.argsort(-s, 1, kind="stable"), 1, kind="stable") + 1.0)   # only the order matters: first guess, second guess, ...
    return p, (f, sg)

START = 20   # the first 20 steps are only learned from; steps 20-99 are predicted

def forward_splits(n, start=START):
    """Before each step: learn from all earlier steps, predict this one. No later decision is ever used."""
    return [(np.arange(t), np.array([t])) for t in range(start, n)]

def block_splits(n, nfold=5):
    """Secondary test: leave out a block of steps and learn from the rest, so also from LATER steps."""
    return [(np.setdiff1d(np.arange(n), te), te) for te in blocks(n, nfold)]

def predict_models(X, y, splits):
    """Probabilities for every model on the predicted steps of each split. The single rule, the choice of properties and the weights are all redone on the training steps."""
    n = len(y)
    models = ["uniform", "list_position_only", "best_single_feature", "full_logit", "sparse_logit"]
    P = {m: np.zeros((n, 20)) for m in models}; info = {"sel": [], "rule": []}
    ok = np.ones(n, bool); ok[0] = False
    for tr, te in splits:
        P["uniform"][te] = 1 / 20
        Xp = one_hot_pos(n)
        w = fit(Xp[tr], y[tr], 3.0); P["list_position_only"][te] = probs(Xp[te], w)
        p, rule = single_rule(X[tr], y[tr], X[te], ok[tr]); P["best_single_feature"][te] = p; info["rule"].append(rule)
        w = fit(X[tr], y[tr], 3.0); P["full_logit"][te] = probs(X[te], w)
        mask, lam = forward_select(X[tr], y[tr])
        w = fit(X[tr], y[tr], lam, mask); P["sparse_logit"][te] = probs(X[te], w); info["sel"].append(mask)
    return P, info

def score(P, y, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    out = {}
    for m, p in P.items():
        q = p[idx]; yy = y[idx]
        top1 = (np.argmax(q + 1e-9 * np.random.RandomState(0).rand(*q.shape), 1) == yy).mean() if m != "uniform" else 0.05
        top3 = (np.argsort(-q, 1)[:, :3] == yy[:, None]).any(1).mean() if m != "uniform" else 0.15
        ll = np.log(np.maximum(q[np.arange(len(yy)), yy], 1e-3)).mean()
        out[m] = (top1, top3, ll)
    return out

def boot_ci(P, y, steps=None, B=1000, seed=1):
    steps = np.arange(len(y)) if steps is None else steps
    rs = np.random.RandomState(seed); n = len(steps)
    res = {m: [] for m in P}
    for _ in range(B):
        idx = steps[rs.randint(0, n, n)]; sc = score(P, y, idx)
        for m in P: res[m].append(sc[m])
    return {m: np.percentile(np.array(v), [2.5, 97.5], axis=0) for m, v in res.items()}

def param_boot(X, y, mask, lam, B=500, seed=2):
    rs = np.random.RandomState(seed); n = len(y); W = []
    for _ in range(B):
        idx = rs.randint(0, n, n); W.append(fit(X[idx], y[idx], lam, mask))
    return np.array(W)

def paired_gain(P, y, idx, a="sparse_logit", b="best_single_feature", B=10000, seed=3):
    """Top-1 accuracy of a minus b on the same steps, with a 95 % bootstrap interval over steps."""
    hit = {m: (np.argmax(P[m][idx], 1) == y[idx]).astype(float) for m in (a, b)}; d = hit[a] - hit[b]
    r = np.random.RandomState(seed).randint(0, len(d), (B, len(d)))
    return float(d.mean()), np.percentile(d[r].mean(1), [2.5, 97.5]).tolist()

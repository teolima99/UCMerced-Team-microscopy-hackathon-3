"""Real use: nobody has corrected anything, so the proofread version is taken out of the evidence and serves only as the truth. Can the three automatic
candidates of each image be put in order? Agreement with the other two (no training) against the trees on all 16 measures,
and against a rule that never looks at the image: always take the program that was best most often on the other batches. python no_proofread.py WORKERS"""
import sys
from multiprocessing import Pool
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import features as f

TRUTH = {}


def one(i):
    """The same 16 measures, computed on the three automatic candidates only; quality = overlap with the proofread one."""
    import tifffile
    S = sorted(f.L[i]); t = next(s for s in S if f.KEY[i][s] == "proofread"); T = tifffile.imread(f.R + f.L[i][t][1]); M = {s: f.L[i][s] for s in S if s != t}; keep = dict(f.L[i]), dict(f.KEY[i])
    f.L[i], first = M, sorted(M)[0]; f.KEY[i] = {**keep[1], first: "proofread"}                         # features.one needs one name as truth: its overlaps are not used
    try: _, batch, out = f.one(i)
    finally: f.L[i], f.KEY[i] = keep
    return batch, [list(o[0].values()) for o in out], [f.iou(tifffile.imread(f.R + M[o[3]][1]), T) for o in out], list(out[0][0]), [keep[1][o[3]] for o in out]


def show(t, s, q):
    rk = lambda a: np.argsort(np.argsort(a)); c = np.array([np.corrcoef(rk(a), rk(b))[0, 1] for a, b in zip(s, q)]); n = np.arange(len(s)); bad = (q < .9).ravel(); o = np.argsort(s.ravel())
    print("%-42s best first %.2f | worst last %.2f | rank correlation %.2f | overlap of the choice, mean %.4f, worst 5 %% %.3f | poor ones found by opening 10, 20 %%: %.2f %.2f" % (t, np.mean(s.argmax(1) == q.argmax(1)), np.mean(s.argmin(1) == q.argmin(1)), c.mean(), q[n, s.argmax(1)].mean(), np.quantile(q[n, s.argmax(1)], .05), *[bad[o[:int(v * bad.size)]].sum() / bad.sum() for v in (.1, .2)]))


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as P: Q = P.map(one, sorted(f.L), chunksize=2)
    B = np.array([q[0] for q in Q]); X = np.array([q[1] for q in Q]); y = np.array([q[2] for q in Q]); names = Q[0][3]; print("images %d, poor candidates (overlap < 0.9) %d of %d" % (len(X), (y < .9).sum(), y.size))
    G = (X - X.mean(1, keepdims=True)) / (X.std((0, 1)) + 1e-9); Z = np.concatenate([X, G, np.sort(G, 1)[:, ::-1][:, :1].repeat(3, 1) - G], -1); s = np.zeros(y.shape)
    for b in np.unique(B):
        tr = B != b
        for k in range(5): s[~tr] -= HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=5., max_features=.3, random_state=k).fit(Z[tr].reshape(-1, Z.shape[-1]), np.log(1.002 - y[tr].ravel())).predict(Z[~tr].reshape(-1, Z.shape[-1])).reshape(-1, 3) / 5
    show("chance", np.random.default_rng(0).random(y.shape), y); show("mean agreement with the other two", X[:, :, names.index("agree_mean")], y); show("overlap with the majority vote", X[:, :, names.index("agree_majority")], y); show("trees, batch left out", s, y)
    n = np.arange(len(y)); r = np.random.default_rng(0).integers(0, len(y), (4000, len(y)))
    W = np.array([q[4] for q in Q]); first = W[n, y.argmax(1)]; w = np.zeros(y.shape)
    for b in np.unique(B): w[B == b] = np.vectorize({v: np.mean(first[B != b] == v) for v in np.unique(W)}.get)(W[B == b])
    show("always the same program", w, y); print("best most often: %s" % {str(v): round(float(np.mean(first == v)), 2) for v in np.unique(W)}, "| median lead of the best over the second, overlap: %.4f" % np.median(np.diff(np.sort(y, 1))[:, -1]))
    for t, g in (("agreement", X[:, :, names.index("agree_mean")]), ("majority vote", X[:, :, names.index("agree_majority")]), ("the same program", w)):
        hit = (s.argmax(1) == y.argmax(1)).astype(float) - (g.argmax(1) == y.argmax(1)); gain = y[n, s.argmax(1)] - y[n, g.argmax(1)]
        print("trees minus %s, 95 %% interval over images: best first %.2f (%.2f to %.2f), overlap of the choice %.4f (%.4f to %.4f) | best first by batch %s" % (t, hit.mean(), *np.quantile(hit[r].mean(1), (.025, .975)), gain.mean(), *np.quantile(gain[r].mean(1), (.025, .975)), " ".join("%+.2f" % hit[B == b].mean() for b in np.unique(B))))

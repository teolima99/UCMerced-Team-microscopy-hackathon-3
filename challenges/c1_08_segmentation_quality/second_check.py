"""The numbers of budget.py counted a second time, by other code: the map on a regular grid of pixels of every image (not random ones), other random
numbers, the level of doubt set on the other batches only, places found in another way, number of poor choices (overlap under 0.9).
python second_check.py -> table on the screen; one process, about 20 minutes, 0.7 GB on disk (outputs/1.8/grid.bin)."""
import warnings
import cv2, numpy as np, tifffile
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier as Map, HistGradientBoostingRegressor as Rank
import features as f, maps, no_proofread as n
warnings.filterwarnings("ignore"); cv2.setNumThreads(1); GRID = "../../outputs/1.8/grid.bin"; I = sorted(f.L); N = len(I); g = np.repeat(np.arange(N), 3); e = np.arange(N); SAME = 11


def collect():
    X, Y, W, wrong, B, M, q, who = [], [], [], [], [], [], [], []
    with open(GRID, "wb") as out:
        for c, i in enumerate(I):
            F, E, _, x, _, _ = maps.evidence(i); o = np.random.default_rng(1000 + c)
            for k in range(3): p = o.integers(0, E[k].size, 2500); X.append(F[k].reshape(14, -1)[:, p].T); Y.append(E[k].ravel()[p]); F[k][:, 4::8, 4::8].reshape(14, -1).T.astype(np.float32).tofile(out); W.append(E[k][4::8, 4::8].ravel()); wrong.append(E[k].mean())
            b, m, u, names, w = n.one(i); B.append(b); M.append(m); q.append(u); who.append(w)
    return [np.array(a) for a in (X, Y, W, wrong, B, M, q, who)] + [names, x.size]


def details(i):
    """Details of the surroundings: where every candidate says background."""
    S = sorted(f.L[i]); x = tifffile.imread(f.R + f.L[i][S[0]][0]).astype(np.float32); m = [tifffile.imread(f.R + f.L[i][s][1]) for s in S]; lo, hi = np.percentile(x, (1, 99)); z = cv2.resize((np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), (768, 512), interpolation=cv2.INTER_AREA)
    u = cv2.resize(cv2.erode((np.max(m, 0) == 0).astype(np.uint8) * 255, np.ones((9, 9))), (768, 512), interpolation=cv2.INTER_NEAREST); k, d = cv2.SIFT_create(800).detectAndCompute(z, u); return np.float32([p.pt for p in k]), np.sqrt(d / d.sum(1, keepdims=True))


def places():
    D = [details(i) for i in I]; A = np.zeros((N, N), int); match = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    for i in range(N):
        for j in range(i + 1, N):
            p = sorted(match.match(D[i][1], D[j][1]), key=lambda v: v.distance)[:150]
            if len(p) < 10: continue
            T, k = cv2.estimateAffinePartial2D(D[i][0][[v.queryIdx for v in p]], D[j][0][[v.trainIdx for v in p]], ransacReprojThreshold=3)
            if T is not None and .5 < np.hypot(T[0, 0], T[1, 0]) < 2: A[i, j] = k.sum()
    return A


def the_map(t, fold):
    F = np.memmap(GRID, np.float32, "r", shape=(3 * N, W.shape[1], 14)); S = np.zeros(W.shape, np.float32); bad = wrong > .02; o = np.zeros_like(W); found = lambda a, k=slice(None): 100 * (a & W)[k].sum() / W[k].sum()
    for b in np.unique(fold):
        tr = (fold != b)[g]; m = Map(max_iter=200, learning_rate=.08, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=5., categorical_features=[0, 2], random_state=5).fit(X[tr].reshape(-1, 14), Y[tr].ravel())
        for j in np.flatnonzero(~tr): S[j] = m.predict_proba(np.array(F[j]))[:, 1]
    S += 1e-7 * np.random.default_rng(3).random(S.shape).astype(np.float32); one, each = S > np.quantile(S, .98), S > np.quantile(S, .98, axis=1, keepdims=True); a = one.mean(1)
    for b in np.unique(fold): k = (fold == b)[g]; o[k] = S[k] > np.quantile(S[~k], .98)
    print(f"map, {t}: wrong area found, all and the {bad.sum()} bad ones: 2 % in one list {found(one):.0f} {found(one, bad):.0f}, 2 % of each {found(each):.0f} {found(each, bad):.0f}, level set on the other parts only {found(o):.0f} {found(o, bad):.0f} (opens {100 * o.mean():.2f} %)")
    print(f"   one list opens: median {np.median(a) * SIZE:.0f} of {SIZE} pixels; bad ones mean {a[bad].mean() * SIZE:.0f}, from {a[bad].min() * SIZE:.0f} to {a[bad].max() * SIZE:.0f}; really wrong among the opened: all {100 * W[one].mean():.0f} %, bad ones {100 * W[bad][one[bad]].mean():.0f} %; bad ones of which at least 89 % is found: {sum(found(one, [j]) >= 89 for j in np.flatnonzero(bad))}")


def ranking(t, fold):
    G = (M - M.mean(1, keepdims=True)) / (M.std((0, 1)) + 1e-9); Z = np.concatenate([M, G, np.sort(G, 1)[:, ::-1][:, :1].repeat(3, 1) - G], -1); s, same = np.zeros(q.shape), np.zeros(q.shape); first = who[e, q.argmax(1)]
    for b in np.unique(fold):
        tr = fold != b; same[~tr] = np.vectorize({v: np.mean(first[tr] == v) for v in np.unique(who)}.get)(who[~tr])
        for r in range(5): s[~tr] -= Rank(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=5., max_features=.3, random_state=r + 20).fit(Z[tr].reshape(-1, Z.shape[-1]), np.log(1.002 - q[tr].ravel())).predict(Z[~tr].reshape(-1, Z.shape[-1])).reshape(-1, 3) / 5
    c = q[e, s.argmax(1)]; print(f"ranking, {t}: best first {np.mean(s.argmax(1) == q.argmax(1)):.2f}, overlap of the choice {c.mean():.4f}, poor choices {(c < .9).sum()} of {N}")
    for u, z in (("agreement", M[:, :, names.index("agree_mean")]), ("majority vote", M[:, :, names.index("agree_majority")]), ("the same program", same)):
        c2 = q[e, z.argmax(1)]; a = c - c2; ci = lambda v: np.quantile([v[j].mean() for j in draw], (.025, .975)); d = (c2 < .9).astype(float) - (c < .9); top = np.sort([a[v].sum() for v in member])[::-1][:3].sum()
        print("   against %-17s overlap %+.4f (%.4f to %.4f), without the three places that help most %+.4f; its poor choices %d, fewer by %d (%.0f to %.0f)" % (u, a.mean(), *ci(a), (a.sum() - top) / N, (c2 < .9).sum(), d.sum(), *(N * ci(d))))


if __name__ == "__main__":
    for i in I: f.L[i] = {s: (f.L[i][sorted(f.L[i])[0]][0], v[1]) for s, v in f.L[i].items()}          # the image is the same file for all candidates
    X, Y, W, wrong, B, M, q, who, names, SIZE = collect(); A = places(); k, l = connected_components(A >= SAME, directed=False); print("%d places; %.0f %% of the images show a place that is also in another batch" % (k, 100 * np.mean([(B[l == l[i]] != B[i]).any() for i in range(N)])))
    member = [np.flatnonzero(l == v) for v in range(k)]; R = np.random.default_rng(11); draw = [np.concatenate([member[v] for v in R.integers(0, k, k)]) for _ in range(5000)]; split = lambda r: (np.random.default_rng(r).permutation(k) % 7)[l]
    ranking("batches left out", B)
    for r in range(5): ranking("places left out, split %d" % r, split(100 + r))
    the_map("batches left out", B); the_map("places left out", split(77)); print("SECOND CHECK DONE")

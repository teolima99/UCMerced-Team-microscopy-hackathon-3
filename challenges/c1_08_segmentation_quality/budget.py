"""Two checks of the published method. (1) The area to open: the most doubtful 2 % of ALL images in one list, against 2 % of EACH image.
(2) The batches show partly the same places: ranking and map once more with whole places left out, and intervals over places instead of images.
python budget.py WORKERS -> tables on the screen, figure outputs/1.8/budget.png. Needs about 1 GB per worker."""
import sys, warnings
from multiprocessing import Pool
import cv2, numpy as np, tifffile
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier as Map, HistGradientBoostingRegressor as Rank
import features as f, maps, no_proofread as n
warnings.filterwarnings("ignore"); cv2.setNumThreads(1); SAME = 8      # details that must agree for "same place"; pairs with 8 or 9 were right in all 4 looked at, with 6 false ones appear


def collect(i):
    """Sampled pixels of maps.py, measures of no_proofread.py, true wrong share of each candidate on all pixels, details outside the segmented parts."""
    Xp, Yp, _, b = maps.sample(i); _, M, q, names, who = n.one(i); S = [s for s in sorted(f.L[i]) if f.KEY[i][s] != "proofread"]; t = next(s for s in f.L[i] if f.KEY[i][s] == "proofread")
    T = tifffile.imread(f.R + f.L[i][t][1]); w = [(tifffile.imread(f.R + f.L[i][s][1]) != T).mean() for s in S]; m = tifffile.imread(f.R + f.L[i][S[0]][1]); x = cv2.resize(tifffile.imread(f.R + f.L[i][S[0]][0]), (1024, 683), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(x, (1, 99)); k, d = cv2.SIFT_create(1200).detectAndCompute(np.clip((x - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), (cv2.resize(m, (1024, 683), interpolation=cv2.INTER_NEAREST) == 0).astype(np.uint8) * 255)
    return np.array(Xp, np.float32), np.array(Yp), b, M, q, names, who, w, np.float32([p.pt for p in k]), d


def agree(a, b):
    """Details of two images that agree with one shift, rotation and zoom."""
    g = [u for u, v in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if u.distance < .75 * v.distance]
    if len(g) < 6: return 0
    A, I = cv2.estimateAffinePartial2D(a[0][[u.queryIdx for u in g]], b[0][[u.trainIdx for u in g]], ransacReprojThreshold=4)
    return int(I.sum()) if A is not None and .4 < np.hypot(A[0, 0], A[1, 0]) < 2.5 else 0


def row(i): return [agree(D[i], D[j]) for j in range(i + 1, len(D))]


def model(X, Y): return Map(max_iter=200, learning_rate=.08, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=5., categorical_features=[0, 2], random_state=0).fit(X.reshape(-1, X.shape[-1]), Y.ravel())


def chance(X, Y, g):
    s = np.zeros(Y.shape)
    for b in np.unique(g): s[g == b] = model(X[g != b], Y[g != b]).predict_proba(X[g == b].reshape(-1, X.shape[-1]))[:, 1].reshape(Y[g == b].shape)
    return s


def order(M, q, g):
    G = (M - M.mean(1, keepdims=True)) / (M.std((0, 1)) + 1e-9); Z = np.concatenate([M, G, np.sort(G, 1)[:, ::-1][:, :1].repeat(3, 1) - G], -1); s = np.zeros(q.shape)
    for b in np.unique(g):
        tr = g != b
        for k in range(5): s[~tr] -= Rank(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=5., max_features=.3, random_state=k).fit(Z[tr].reshape(-1, Z.shape[-1]), np.log(1.002 - q[tr].ravel())).predict(Z[~tr].reshape(-1, Z.shape[-1])).reshape(-1, 3) / 5
    return s


def opened(s, share):
    """Pixels opened when a person looks at this share of the area: all images in one list, or the same share of each."""
    k = int(share * s.size); one = np.zeros(s.size, bool); one[np.argsort(-s.ravel(), kind="stable")[:k]] = True; each = np.zeros(s.shape, bool); np.put_along_axis(each, np.argsort(-s, 1, kind="stable")[:, :int(share * s.shape[1])], True, 1); return one.reshape(s.shape), each


if __name__ == "__main__":
    W = int(sys.argv[1]); I = sorted(f.L); R = np.random.default_rng(0)
    with Pool(W) as P: Q = P.map(collect, I, chunksize=2)
    X, Y, B, M, q, _, who, w = [np.array([a[k] for a in Q]) for k in range(8)]; names = Q[0][5]; D = [a[8:] for a in Q]; N = len(I)
    s = chance(X, Y, B); y = Y.reshape(3 * N, -1); bad = w.ravel() > .02; tie = 1e-6 * R.random(Y.shape); rule = 2 - X[..., 1] - X[..., 4] / 100 + tie
    print("segmentations with more than 2 %% wrong: %d of %d, in %d images; they hold %.0f %% of all the wrong area" % (bad.sum(), bad.size, len(set(np.flatnonzero(bad) // 3)), 100 * y[bad].sum() / y.sum()))
    print("share of the wrong area found       | 2 % of all, one list: all, the bad ones | 2 % of each: all, the bad ones | 5 % of each: all, the bad ones")
    for t, v in (("learned map", s), ("disagreement, then nearest border", rule), ("a perfect map", Y + tie)):
        a, b = opened(v.reshape(3 * N, -1), .02); c = opened(v.reshape(3 * N, -1), .05)[1]; g = lambda z, k=slice(None): (z & y)[k].sum() / y[k].sum(); print(f"{t:35s} | {g(a):.2f} {g(a, bad):.2f} | {g(b):.2f} {g(b, bad):.2f} | {g(c):.2f} {g(c, bad):.2f}")
        if t == "learned map": cut = np.sort(v.ravel())[-int(.02 * v.size)]; print("   one list opens every pixel above a chance of error of %.3f: median segmentation %.1f %% of its area, the bad ones %.1f %% (mean), at most %.1f %%" % (cut, 100 * np.median(a.mean(1)), 100 * a[bad].mean(), 100 * a.mean(1).max()))
    with Pool(W) as P: V = P.map(row, range(N), chunksize=1)
    A = np.zeros((N, N), int)
    for i, r in enumerate(V): A[i, i + 1:] = r
    for t in (SAME, 15, 30): k, l = connected_components(A >= t, directed=False); print("at least %d details agree: %d places; %.0f %% of the images show a place that is also in another batch" % (t, k, 100 * np.mean([(B[l == l[i]] != B[i]).any() for i in range(N)])))
    k, l = connected_components(A >= SAME, directed=False); e = np.arange(N); first = who[e, q.argmax(1)]; fixed = np.zeros(q.shape)
    for b in np.unique(B): fixed[B == b] = np.vectorize({v: np.mean(first[B != b] == v) for v in np.unique(who)}.get)(who[B == b])
    rival = {"agreement": M[:, :, names.index("agree_mean")], "majority vote": M[:, :, names.index("agree_majority")], "the same program": fixed}; member = [np.flatnonzero(l == v) for v in range(k)]; draw = [np.concatenate([member[v] for v in R.integers(0, k, k)]) for _ in range(4000)]
    for t, g in [("batches left out", B)] + [("places left out, draw %d" % r, (np.random.default_rng(r).permutation(k) % 7)[l]) for r in range(3)]:
        o = order(M, q, g); hit = o.argmax(1) == q.argmax(1); v = q[e, o.argmax(1)]; print("%s: best first %.2f, worst last %.2f, overlap of the choice %.4f" % (t, hit.mean(), np.mean(o.argmin(1) == q.argmin(1)), v.mean()))
        for u, z in rival.items(): a, b = hit.astype(float) - (z.argmax(1) == q.argmax(1)), v - q[e, z.argmax(1)]; print("   minus %-17s best first %+.2f (%.2f to %.2f), overlap %+.4f (%.4f to %.4f), intervals over places" % (u, a.mean(), *np.quantile([a[j].mean() for j in draw], (.025, .975)), b.mean(), *np.quantile([b[j].mean() for j in draw], (.025, .975))))
    v = chance(X, Y, (np.random.default_rng(0).permutation(k) % 7)[l]).reshape(3 * N, -1); a, b = opened(v, .02); print("map with places left out: one list %.2f, each image %.2f" % ((a & y).sum() / y.sum(), (b & y).sum() / y.sum()))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    J = np.argwhere(w > .02); J = J[np.argsort(w[w > .02])]; fig, ax = plt.subplots(2, 4, figsize=(16, 6.9))
    for r, (i, c) in enumerate((J[len(J) // 2], J[-1])):
        F, E, _, x, _, _ = maps.evidence(I[i]); p = model(X[B != B[i]], Y[B != B[i]]).predict_proba(F[c].reshape(F.shape[1], -1).T)[:, 1].reshape(x.shape); z = np.clip((x - np.percentile(x, 1)) / np.ptp(np.percentile(x, (1, 99))), 0, 1); z = np.stack([z] * 3, -1)
        few = np.zeros(p.size, bool); few[np.argsort(-p.ravel(), kind="stable")[:int(.02 * p.size)]] = True; few = few.reshape(p.shape); many = p >= cut; print("figure: %s, %s, wrong %.1f %%, found: %.0f %% with 2 %% of this image, %.0f %% with every pixel above the cut (%.1f %% of the image)" % (I[i], who[i, c], 100 * E[c].mean(), 100 * (few & E[c]).sum() / E[c].sum(), 100 * (many & E[c]).sum() / E[c].sum(), 100 * many.mean()))
        for h, mask, col, t in ((0, None, None, ("Middle one of the 17 bad segmentations", "The worst of the 17")[r]), (1, E[c], (1, .15, .1), "Really wrong: %.0f %% of the area" % (100 * E[c].mean())), (2, few, (1, .85, 0), "2 %% of this image opened:\n%.0f %% of the wrong area found" % (100 * (few & E[c]).sum() / E[c].sum())), (3, many, (1, .85, 0), "Same level of doubt in all images:\n%.0f %% opened, %.0f %% of the wrong area found" % (100 * many.mean(), 100 * (many & E[c]).sum() / E[c].sum()))):
            g = z.copy()
            if mask is not None: g[mask] = col
            ax[r, h].imshow(g[::2, ::2]); ax[r, h].set_title(t, fontsize=11.5); ax[r, h].axis("off")
    plt.tight_layout(h_pad=1.5); plt.savefig("../../outputs/1.8/budget.png", dpi=75); print("BUDGET DONE")

"""Where is a segmentation wrong? A map of doubt for each of the three automatic candidates, WITHOUT the proofread one among the evidence: in real use there is none.
A pixel is wrong if its class differs from the proofread one. Boosted trees on what is seen around the pixel, trained on the other batches (one batch left out at a time).
python maps.py WORKERS -> table: share of the wrong area found when a person looks at the most doubtful 1, 2, 5, 10 % of the area; figure outputs/1.8/maps.png"""
import sys
from multiprocessing import Pool
import numpy as np, tifffile, cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from features import L, KEY, R, CL, border
NAMES = ("own class", "others that agree", "class of the others", "others agree with each other", "distance to own border", "distance to a disagreement", "grey: far from own class", "grey: far from the others' class",
         "grey: own minus others", "grey: own minus nearest class", "edge strength", "local contrast", "size of own region", "grey level"); N = 4000


def evidence(i):
    """For the three models: array (3, features, H, W), wrong (3, H, W), names."""
    S = [s for s in sorted(L[i]) if KEY[i][s] != "proofread"]; t = next(s for s in L[i] if KEY[i][s] == "proofread"); x = tifffile.imread(R + L[i][S[0]][0]).astype(np.float32); M = np.stack([tifffile.imread(R + L[i][s][1]) for s in S]); T = tifffile.imread(R + L[i][t][1])
    sm = gaussian_filter(x, 1.5); g = gaussian_filter(x, 2.5); gy, gx = np.gradient(g); e = np.hypot(gx, gy); e /= np.percentile(e, 90) + 1e-6; sd = np.sqrt(np.maximum(gaussian_filter(x * x, 5) - gaussian_filter(x, 5) ** 2, 0)); sd /= np.median(sd) + 1e-6
    same = (M[0] == M[1]) & (M[1] == M[2]); med, wid = {}, {}; spread = sm.std() + 1e-6
    for c in (0,) + CL: v = sm[same & (M[0] == c)]; med[c], wid[c] = (np.median(v), v.std() + .1 * spread) if len(v) > 200 else (np.nan, np.nan)
    Z = np.stack([np.abs(sm - med[c]) / wid[c] for c in (0,) + CL]); near = np.nanmin(Z, 0) if np.isfinite(Z).any() else np.zeros_like(sm); z = lambda m: np.take_along_axis(Z, np.clip(m, 0, 4).astype(int)[None], 0)[0]
    dd = np.minimum(distance_transform_edt(same), 60); out = []
    for k in range(3):
        a, b = [M[j] for j in range(3) if j != k]; m = M[k]; n = (a == m).astype(np.float32) + (b == m); alt = np.where(a == m, np.where(b == m, m, b), a); zo, za = z(m), z(alt); size = np.zeros(m.shape, np.float32)
        for c in (0,) + CL: q, r = label(m == c); size += np.where(m == c, np.log10(np.bincount(q.ravel())[q] + 1), 0)
        out.append(np.stack([m, n, alt, a == b, np.minimum(distance_transform_edt(~border(m)), 60), dd, zo, za, zo - za, zo - near, e, sd, size, (sm - sm.mean()) / spread]).astype(np.float32))
    return np.stack(out), M != T[None], [KEY[i][s] for s in S], x, M, T


def sample(i):
    F, W, who, *_ = evidence(i); o = np.random.default_rng(int.from_bytes(i.encode()[-4:], "little")); p = o.integers(0, W[0].size, (3, N)); return [F[k].reshape(len(NAMES), -1)[:, p[k]].T for k in range(3)], [W[k].ravel()[p[k]] for k in range(3)], who, L[i][sorted(L[i])[0]][0].split("/")[2]


def found(score, wrong, f): o = np.argsort(-score, kind="stable")[:int(f * len(score))]; return wrong[o].sum() / wrong.sum()


if __name__ == "__main__":
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.metrics import roc_auc_score
    I = sorted(L)
    with Pool(int(sys.argv[1])) as P: Q = P.map(sample, I, chunksize=2)
    X = np.array([q[0] for q in Q]); Y = np.array([q[1] for q in Q]); who = np.array([q[2] for q in Q]); B = np.array([q[3] for q in Q]); s = np.zeros(Y.shape); rng = np.random.default_rng(0); cut = slice(None); models = {}
    for b in np.unique(B):
        tr = B != b; m = models[b] = H(max_iter=200, learning_rate=.08, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=5., categorical_features=[0, 2], random_state=0).fit(X[tr].reshape(-1, len(NAMES)), Y[tr].ravel()); s[~tr] = m.predict_proba(X[~tr].reshape(-1, len(NAMES)))[:, 1].reshape(Y[~tr].shape)
    tie = 1e-6 * rng.random(Y.shape); n = X[..., 1]; R0 = {"how many of the other two disagree": 2 - n + tie, "the same, then nearest to a border": 2 - n - X[..., 4] / 100 + tie, "nearest to a border": -X[..., 4] + tie, "learned map": s}
    print("wrong area: %.2f %% of the pixels; of it, all three models wrong in the same way (agreement cannot see it): %.0f %%" % (100 * Y.mean(), 100 * (Y & (n == 2)).sum() / Y.sum()))
    for k, v in R0.items(): print(f"{k:38s} area looked at 1, 2, 5, 10 %: wrong area found " + " ".join("%.2f" % found(v.ravel(), Y.ravel(), f) for f in (.01, .02, .05, .1)) + "  AUC %.3f" % roc_auc_score(Y.ravel(), v.ravel()))
    print("by batch, at 5 %: learned", " ".join("%.2f" % found(s[B == b].ravel(), Y[B == b].ravel(), .05) for b in np.unique(B)), "| disagreement", " ".join("%.2f" % found(R0["how many of the other two disagree"][B == b].ravel(), Y[B == b].ravel(), .05) for b in np.unique(B)))
    h = Y & (n == 2); k = n == 2; print("only where all three agree, 5 %% of that area: learned %.2f, nearest to a border %.2f of the shared errors" % (found(s[k], Y[k], .05), found(R0["nearest to a border"][k], Y[k], .05)))
    print("is the number right? predicted chance -> share really wrong:", " ".join("%.2f->%.2f" % (s[q].mean(), Y[q].mean()) for a, c in ((0, .02), (.02, .1), (.1, .3), (.3, .6), (.6, 1.01)) for q in [(s >= a) & (s < c)] if q.sum() > 500))
    for m in np.unique(who): q = who == m; print(m, "wrong %.2f %%, found at 5 %%: %.2f" % (100 * Y[q].mean(), found(s[q].ravel(), Y[q].ravel(), .05)))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    w = Y.mean(2).max(1); pick = np.argsort(w)[[len(w) // 2, int(.85 * len(w)), int(.97 * len(w))]]; fig, ax = plt.subplots(3, 4, figsize=(16, 10))
    for a, j in zip(ax, pick):
        F, W, names, x, M, T = evidence(I[j]); k = int(W.mean((1, 2)).argmax()); p = models[B[j]].predict_proba(F[k].reshape(len(NAMES), -1).T)[:, 1].reshape(x.shape)
        a[0].imshow(x, cmap="gray", vmin=np.percentile(x, 1), vmax=np.percentile(x, 99)); a[0].set_title(f"image ({B[j]})"); a[1].imshow(M[k], cmap="tab10", vmin=0, vmax=9, interpolation="nearest"); a[1].set_title(f"candidate, {100*W[k].mean():.1f} % wrong"); a[2].imshow(p, cmap="magma", vmin=0, vmax=1); a[2].set_title("predicted chance of error"); a[3].imshow(W[k], cmap="gray"); a[3].set_title("really wrong"); [q.axis("off") for q in a]
    plt.tight_layout(); plt.savefig("../../outputs/1.8/maps.png", dpi=65); print("MAPS DONE")

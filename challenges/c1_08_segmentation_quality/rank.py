"""Ranking of the four candidates from the evidence, one batch left out at a time. Chance is 25 % for the first place."""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
warnings.filterwarnings('ignore')
Z = np.load("../../outputs/1.8/features.npz"); X, who, iou, batch, names = Z["X"], Z["who"], Z["iou"], Z["batch"], list(Z["names"])
truth = who == "proofread"; G = (X - X.mean(1, keepdims=True)) / (X.std((0, 1)) + 1e-9)
rk = lambda a: np.argsort(np.argsort(a, 1), 1)


def show(t, s):
    top = truth[np.arange(len(s)), s.argmax(1)]; models = [(np.corrcoef(rk(s[[i]][:, ~truth[i]])[0], rk(iou[[i]][:, ~truth[i]])[0])[0, 1]) for i in range(len(s))]
    worst = np.mean([s[i].argmin() == iou[i].argmin() for i in range(len(s))]); got = iou[np.arange(len(s)), s.argmax(1)]
    print(f"{t:34s} proofread first {top.mean():.3f} (by batch {' '.join('%.2f' % top[batch == b].mean() for b in np.unique(batch))}) | worst found {worst:.3f} | rank corr among the 3 models {np.mean(models):.2f} | IoU of the pick, mean {got.mean():.4f} worst 5% {np.quantile(got, .05):.3f}")


def cv(cols):
    s = np.zeros(truth.shape); k = [names.index(c) for c in cols]
    for b in np.unique(batch):
        tr = batch != b; a = np.concatenate([(G[tr][:, i][truth[tr][:, i] & ~truth[tr][:, j]] - G[tr][:, j][truth[tr][:, i] & ~truth[tr][:, j]])[:, k] for i in range(4) for j in range(4) if i != j])
        m = LogisticRegression(C=.3, fit_intercept=False, max_iter=2000).fit(np.r_[a, -a], np.r_[np.ones(len(a)), np.zeros(len(a))]); s[batch == b] = G[batch == b][:, :, k] @ m.coef_[0]
    return s


def trees(target, seeds=5):
    """Boosted trees on the evidence of a candidate next to that of its three rivals. target: 'best' or 'iou'."""
    F = np.concatenate([X, G, np.sort(G, 1)[:, ::-1][:, :1].repeat(4, 1) - G], -1); s = np.zeros(truth.shape)
    for b in np.unique(batch):
        tr = batch != b; A, B = F[tr].reshape(-1, F.shape[-1]), F[~tr].reshape(-1, F.shape[-1])
        for k in range(seeds):
            kw = dict(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=5., max_features=.3, random_state=k)
            if target == "best": v = HistGradientBoostingClassifier(**kw).fit(A, truth[tr].ravel()).decision_function(B)
            else: v = -HistGradientBoostingRegressor(**kw).fit(A, np.log(1.002 - iou[tr].ravel())).predict(B)
            s[~tr] += v.reshape(-1, 4) / seeds
    return s


if __name__ == "__main__":
    print("images", len(X), "median IoU of the models", {m: round(float(np.median(iou[who == m])), 3) for m in np.unique(who)}); show("random", np.random.default_rng(0).random(truth.shape)); show("mean agreement, no training", X[:, :, names.index("agree_mean")])
    groups = {g: [n for n in names if n.startswith(g)] for g in ("agree", "edge", "shape", "inside")}
    for g in groups: show("learned: " + g, cv(groups[g]))
    show("learned: all", cv(names))
    a, b, l = trees("best"), trees("iou"), cv(names); z = lambda v: (v - v.mean(1, keepdims=True)) / v.std()
    show("trees: which is proofread", a); show("trees: how good (IoU)", b); show("linear + trees", z(l) + z(a)); show("linear + both trees", z(l) + z(a) + z(b))
    s = z(l) + z(a) + z(b); o = np.sort(s, 1); sure = o[:, -1] - o[:, -2]; top = truth[np.arange(len(s)), s.argmax(1)]
    print("if only the clearest are trusted:", " ".join("%d%%: %.2f" % (100 * f, top[np.argsort(-sure)[:int(f * len(s))]].mean()) for f in (.25, .5, .75, 1)))
    bad = (iou < .9); h = np.exp(-b).ravel(); from_ = np.argsort(-h); plain = np.argsort(X[:, :, names.index("agree_mean")].ravel()); print("the same by mean agreement: %s" % [round(float(bad.ravel()[plain[:int(f * bad.size)]].sum() / bad.sum()), 2) for f in (.1, .2)]); print("poor candidates (IoU < 0.9): %d of %d; found when the reviewer opens the worst 10%%, 20%% by predicted quality: %s" % (bad.sum(), bad.size, [round(float(bad.ravel()[from_[:int(f * bad.size)]].sum() / bad.sum()), 2) for f in (.1, .2)]))

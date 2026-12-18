"""Carbide fraction from the SEM views acquired so far, with an error bound. Uses images only; labels enter only in fit()."""
import numpy as np
from scipy.ndimage import gaussian_filter as G, gaussian_gradient_magnitude as GG
from sklearn.ensemble import RandomForestClassifier

BIN = 4                                              # 1024 px crop -> 256 x 256 blocks
LADDER = ("bse_low", "se_low", "bse_high", "se_high")  # order of acquisition = order of dwell cost


def blocks(a):
    h, w = (np.array(a.shape) // BIN) * BIN
    return np.asarray(a[:h, :w], float).reshape(h // BIN, BIN, w // BIN, BIN).swapaxes(1, 2)


def features(image, flat=True):
    """Grey level and roughness at several scales. Grey level is set to 0 and 1 at the two main greys of the image itself,
    read on the flatter half of the image: the phases are plateaus, the etched trenches around the carbides are not.
    flat=False is our first version, which took the trenches for a phase (see README); it also used 200 trees, kept to repeat it exactly."""
    b = blocks(image); noise = b.std((2, 3)); x = b.mean((2, 3))
    s = G(x, 2); g = GG(x, 2)
    if flat: s = s[g < np.median(g)]
    lo, hi = np.percentile(s, [10, 90])
    for _ in range(30):                              # two-means on the smoothed greys
        d = s > (lo + hi) / 2; lo, hi = s[~d].mean(), s[d].mean()
    x = np.clip((x - lo) / (hi - lo), -2, 3); noise = noise / (hi - lo)
    out = [x, G(noise, 2), GG(x, 1), GG(x, 2), G(x, 2) - G(x, 16)]
    for k in (1, 2, 4, 8):
        m = G(x, k); out += [m, np.sqrt(np.maximum(G(x * x, k) - m * m, 0))]
    return np.stack(out, -1).astype(np.float32)


class FractionModel:
    """Random forest on the pixels of the training regions (equal number of pixels per region)."""

    def __init__(self, seed=0, per_region=4000, trees=100):
        self.seed, self.n, self.trees = seed, per_region, trees

    def fit(self, stacks, labels):
        rng = np.random.default_rng(self.seed); X, Y = [], []
        for f, y in zip(stacks, labels):
            y = blocks(y).mean((2, 3)) > 0.5; i = rng.choice(y.size, self.n, replace=False)
            X.append(f.reshape(-1, f.shape[-1])[i]); Y.append(y.ravel()[i])
        self.rf = RandomForestClassifier(self.trees, min_samples_leaf=20, n_jobs=4, random_state=self.seed).fit(np.vstack(X), np.hstack(Y))
        return self

    def predict(self, stack):
        """Probability map, carbide fraction (%), ambiguous area (%): the area that would be wrong if each pixel errs as often as the forest says."""
        p = self.rf.predict_proba(stack.reshape(-1, stack.shape[-1]))[:, 1].reshape(stack.shape[:2])
        return p, 100 * float((p > 0.5).mean()), 100 * float(np.minimum(p, 1 - p).mean())


class Estimator:
    """One model per set of views, plus the factor that turns ambiguous area into an error bound.

    Factor: train on one training specimen, predict the other, both ways; take the largest |error| / ambiguous area of those 8 regions.
    Like split conformal prediction, but regions of one specimen are not independent: with two training specimens no method can promise
    more than 2 of 3 bounds for a new specimen."""

    def __init__(self, regions, image, label, seed=0, cache=None, flat=True):
        self.regions, self.image, self.label, self.seed, self.flat = regions, image, label, seed, flat
        self.cache = {} if cache is None else cache; self.models = {}
        self.specimens = sorted({r["specimen"] for r in regions})

    def stack(self, roi, views, image=None):
        for v in views:
            if (roi, v) not in self.cache: self.cache[roi, v] = features((image or self.image)(roi, v), self.flat)
        return np.concatenate([self.cache[roi, v] for v in views], -1)

    def _fit(self, regions, views):
        return FractionModel(self.seed, trees=100 if self.flat else 200).fit([self.stack(r["roi"], views) for r in regions], [self.label(r["roi"]) for r in regions])

    def model(self, views):
        if views not in self.models:
            ratio, error = [], []
            for s in self.specimens:
                m = self._fit([r for r in self.regions if r["specimen"] != s], views)
                for r in self.regions:
                    if r["specimen"] == s:
                        _, f, a = m.predict(self.stack(r["roi"], views))
                        error.append(abs(f - 100 * self.label(r["roi"]).mean())); ratio.append(error[-1] / a)
            self.models[views] = self._fit(self.regions, views), ratio, float(np.mean(error))
        return self.models[views]

    def estimate(self, roi, views):
        """Carbide fraction (%), error bound (points), probability map."""
        m, k, _ = self.model(views); p, f, a = m.predict(self.stack(roi, views))
        return f, max(k) * a, p


def useful(estimator, n):
    """Did any longer set of views measure the calibration regions (training specimens only) better than the first n views?"""
    return any(estimator.model(LADDER[:m])[2] < estimator.model(LADDER[:n])[2] for m in range(n + 1, 5))


def decide(replay, roi, estimator, tolerance, stop_if_useless=True):
    """Acquire views in order of cost. Accept when the error bound is within the tolerance. Otherwise ask for the next view,
    or abstain when no view is left or (stop_if_useless) when more views did not help on the training specimens."""
    trace = []
    for i, view in enumerate(LADDER):
        obs = replay.request(view); estimator.stack(roi, (view,), lambda *_: obs.image)
        f, u, p = estimator.estimate(roi, LADDER[:i + 1])
        more = i < 3 and (not stop_if_useless or useful(estimator, i + 1))
        action = "accept" if u <= tolerance else "request " + LADDER[i + 1] if more else "abstain"
        trace.append(dict(step=i + 1, view=view, fraction=f, bound=u, cost=replay.cost, action=action))
        if action in ("accept", "abstain"): break
    return trace

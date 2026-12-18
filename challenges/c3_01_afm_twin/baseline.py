"""The published method as baseline: Liu, Proksch, Bemis et al., arXiv 2408.04055. Bayesian optimisation of free amplitude and setpoint on a reward computed from one
scan line: trace-retrace agreement of the height, phase kept on the attractive side of 90 degrees and near 120 degrees.
The reward is the function `reward_grid` of the authors' benchmark notebook (github.com/RichardLiuCoding/spmsimu, MIT licence), rewritten here for one line; the
optimiser is our own short version of theirs (Gaussian process and expected improvement on a 20 x 20 grid after 5 random points), with scikit-learn instead of BoTorch.
It is a simplified version, and the simplifications make its SEARCH rougher than the paper's: the paper limits the free amplitude from the probe and the roughness (0.15 to
5.9 nm in their TiO2 example) and favours small amplitudes and high setpoints while searching; we do neither, and 1 V is 54 nm of free amplitude on this twin. The paper's
equation 1 also has terms for distance and contrast that the notebook's function lacks.
Heights are in nm. The integral gain stays at the twin's default, as in their two-parameter version."""
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

RATIOS = np.linspace(.2, .95, 20)                 # setpoint / free amplitude; the free amplitude runs from 0.1 V to `amax`


def reward(line, offset=0.):
    d = {c: {k.lower(): v for k, v in q.items()} for c, q in line.data.items()}; h1, h2 = d["Height"]["trace"] * 1e9, d["Height"]["retrace"] * 1e9; p1, p2 = d["Phase"]["trace"], d["Phase"]["retrace"]
    height = np.sum(np.abs(h1 - h2) / (h1 - h1.min() + 1)) * 1e2; m1, m2 = (np.sum(90 + offset - np.minimum(p, 90 + offset)) for p in (p1, p2))
    return float(-np.log((np.mean(np.abs(p1 - 120)) + np.e) * abs(height * np.log(max(np.e, m1 * m2)))))


def published(p, budget, seeds=5, gain=30., rate=1., rng=0, amax=2.):
    """Spends `budget` scan lines (two per trial: the first after a change is a transient) and returns the trial with the highest reward."""
    rng = np.random.default_rng(rng); X = np.array([(a, r) for a in range(20) for r in range(20)]) / 19.; seen, y, rows = [], [], []
    while p.n + 2 <= budget:
        if len(seen) < seeds: i = int(rng.integers(len(X)))
        else:
            gp = GaussianProcessRegressor(ConstantKernel() * Matern(length_scale=.3, nu=2.5) + WhiteKernel(.01), normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(X[seen], y)
            m, s = gp.predict(X, return_std=True); z = (m - max(y)) / (s + 1e-9); ei = (m - max(y)) * norm.cdf(z) + s * norm.pdf(z); ei[seen] = -1; i = int(ei.argmax())
        a, r = np.linspace(.1, amax, 20)[i // 20], RATIOS[i % 20]; d = p(1, A0=float(a), ratio=float(r), gain=gain, rate=rate); seen.append(i); y.append(reward(p.last)); rows.append(dict(d, reward=y[-1]))
    return rows[int(np.argmax(y))], rows

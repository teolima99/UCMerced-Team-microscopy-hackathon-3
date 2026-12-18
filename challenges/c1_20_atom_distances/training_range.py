"""Which van der Waals gaps did the network with varied crystals see in training? The random displacements of varied.py (class Draw) are drawn again, without the images.
python training_range.py   (reads outputs/1.20/recipes.npz of `varied.py fits`)"""
import numpy as np
from data import ROOT, PX
z = np.load(ROOT / "outputs/1.20/recipes.npz"); o = np.random.default_rng(0); G, B = [], []
for _ in range(20000):
    j = o.integers(len(z["bg"])); ok = z["p"][j, :, 0] < 9e3; p, k, l, e = z["p"][j][ok].astype(float), z["k"][j][ok], z["l"][j][ok], z["e"][j].astype(float); n = l.max() + 1; kind = np.array([np.bincount(k[l == a]).argmax() if (l == a).any() else -1 for a in range(n)])
    th = (o.random() - .5) * .6; A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ (np.eye(2) + .03 * o.normal(size=(2, 2)).clip(-2, 2)); q = p + o.normal(size=(n, 2))[l] * o.random() * 3. + o.normal(size=p.shape) * o.random() * 4.
    f = np.linalg.inv(A).T @ e; f /= np.linalg.norm(f); h = (q @ A.T) @ f; H = np.array([h[l == a].mean() if (l == a).sum() > 2 else np.nan for a in range(n)]); h0 = p @ e; H0 = np.array([h0[l == a].mean() if (l == a).sum() > 2 else np.nan for a in range(n)])
    g = [(abs(H[a + 1] - H[a]) * PX, abs(H0[a + 1] - H0[a]) * PX) for a in range(n - 1) if kind[a] == kind[a + 1] == 0]; G += [x for x, _ in g if x == x]; B += [y for _, y in g if y == y]
G = np.array(G); print("gaps of the undistorted recipes: %.0f +- %.1f pm" % (np.mean(B), np.std(B))); print("gaps drawn in training (%d): mean %.0f, spread %.0f pm; 2.5-97.5 %%: %.0f to %.0f; 0.5-99.5 %%: %.0f to %.0f" % (len(G), G.mean(), G.std(), *np.percentile(G, [2.5, 97.5, .5, 99.5])))
for a in (239, 299): print("below" if a < 269 else "above", a, "pm: %.1f %%" % (100 * np.mean(G < a if a < 269 else G > a)))

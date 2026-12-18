"""python table.py FILE.csv [GROUP ...]   summary per method. 'reachable' = even a perfect user of 16 pairs could meet the tolerance."""
import sys
import numpy as np, pandas as pd
from trust import TOL, Z, Geometry

G = Geometry()


def pairs_needed(counts, vis):
    """Physics only: pairs for a 95 % error bar of +-TOL from shot noise at the kit's aperture (true dose and contrast)."""
    amp2 = (counts * vis / 2) ** 2
    return np.where(amp2 > 0, 2 * counts * G.flat / np.maximum(amp2, 1e-12) * (Z / TOL) ** 2, np.inf)


def wilson(k, n):
    if n == 0: return (np.nan, np.nan)
    p, z = k / n, 1.96
    c, d = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return c - d, c + d


def summary(d, names=None):
    out = []
    for m, g in d.groupby("method", sort=False):
        if names and m not in names: continue
        acc = g[g.decision == "accept"]; wrong = (acc.error > TOL).sum(); lo, hi = wilson(wrong, len(acc))
        out.append(dict(method=m, scenes=len(g), accepted=len(acc) / len(g), wrong_acc=wrong / max(len(acc), 1), wrong_lo=lo, wrong_hi=hi, wrong_all=wrong / len(g),
                        cover_all=g.covers.mean(), cover_acc=acc.covers.mean() if len(acc) else np.nan, half_acc=acc.half.median(), mae_acc=acc.error.mean(),
                        rmse_acc=acc.phase_rmse.mean(), grad_acc=acc.grad_rmse.mean(), frames=2 * g.pairs.mean(), frames_per_acc=2 * g.pairs.sum() / max(len(acc), 1)))
    return pd.DataFrame(out)


MAIN = ["fixed 4 pairs", "fixed 16 pairs", "kit gate", "ours", "ours, no early stop", "ours, Poisson noise assumed"]
if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 4)
    d = pd.read_csv(sys.argv[1], low_memory=False)
    for grp in sys.argv[2:] or d.group.unique():
        e = d[d.group == grp]
        q = e[e.method == "ours"]
        print(f"\n== {grp}: {len(q)} scenes; reachable with 16 pairs: {np.mean(pairs_needed(q.counts.values, q.visibility.values) <= 16):.3f}")
        print(summary(e, MAIN + [f"{a} at {n}" for a in ("ours", "kit") for n in (4, 8, 16)]).to_string(index=False))

"""Does our error bound choose better than chance which regions get a second image?   python budgets.py OUT [seed]
The starter's protocol: all regions start with the short BSE image; in every specimen k of the 4 regions also get the long BSE image (both are paid).
Ours: the k regions with the largest bound. Control: k regions at random, seeds 0-19. All budgets k = 0..4 are shown. Works on the saved steps_*.csv."""
import pathlib, sys
import numpy as np, pandas as pd


def budgets(steps):
    """One row per budget. Error in points and cost in us per pixel: mean over regions, then over specimens."""
    low, high = (steps[steps["views"] == v].set_index("roi") for v in ("bse_low", "bse_low+bse_high"))
    folds = [g.index.to_numpy() for _, g in low.groupby("specimen")]; rows = []

    def result(chosen):
        e = low.error.copy(); c = low.cost.copy(); e[chosen] = high.error[chosen]; c[chosen] = high.cost[chosen]
        return np.mean([e[f].mean() for f in folds]), np.mean([c[f].mean() for f in folds]) / 2**20, int((e > 5).sum())

    for k in range(5):
        ours = result(np.concatenate([low.bound[f].sort_values(ascending=False).index[:k] for f in folds])); rnd = []
        for i in range(20):
            rng = np.random.default_rng(i); rnd.append(result(np.concatenate([rng.permutation(f)[:k] for f in folds]))[0])
        rows.append({"upgraded per specimen": k, "cost": ours[1], "ours: error": ours[0], "ours: over 5 points": ours[2], "random: mean error": np.mean(rnd),
                     "random: lowest": min(rnd), "random: highest": max(rnd), "random seeds at least as good": int((np.array(rnd) <= ours[0] + 1e-9).sum())})
    return pd.DataFrame(rows).round(2)


if __name__ == "__main__":
    out, seed = pathlib.Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "0"
    t = budgets(pd.read_csv(out / f"steps_{seed}.csv")); t.to_csv(out / f"budgets_{seed}.csv", index=False); print(t.to_string(index=False))

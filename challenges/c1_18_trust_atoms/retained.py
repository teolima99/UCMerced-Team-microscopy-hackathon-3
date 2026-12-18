"""python retained.py test|experimental : error against retained images, and the predicted columns.
Images are ranked by the confidence of the network's own list (`direct`); the same ranking is used for the four ways of measuring.
Writes results/retained_<which>.csv (coverage table) and results/predictions_<which>.csv (columns found by `direct`)."""
import csv, sys
from evaluate import *

COV = (0.25, 0.5, 0.75, 0.9, 1.0)

if __name__ == "__main__":
    which = sys.argv[1]; R, P = {}, []
    for name, img, ref, noise in load(which):
        M = methods(img); conf = M["direct"]["image_confidence"]
        for k, v in M.items():
            R.setdefault(k, []).append(dict(localization_metrics(v["xy"], ref), image_confidence=conf, image_id=name, noise=noise))
        d = M["direct"]
        for (x, y), c, e in zip(d["xy"], d["confidence"], d["error"]): P.append((name, f"{x:.3f}", f"{y:.3f}", f"{c:.3f}", f"{e:.3f}"))
    rows = []
    for k, r in R.items():
        for c in selective_curve(r, fractions=COV):
            me = c["mean_error_px"]
            rows.append((k, c["coverage"], c["accepted_images"], round(c["f1"], 4), round(c["precision"], 4), round(c["recall"], 4), "" if me is None else round(me, 4), round(c["accepted_failure_rate"], 4)))
    with open(f"results/retained_{which}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("method coverage images f1 precision recall mean_error_px failure_rate_f1_below_0.8".split()); w.writerows(rows)
    with open(f"results/predictions_{which}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("image x_px y_px probability expected_error_px".split()); w.writerows(P)
    for r in rows: print(*r)

"""Mean count error of raster_count against a fixed answer, with an interval. The pass rate (within 15 %) cannot separate them.

Reads the scorings of seeds 501-548: 12 new seeds on each of four twins that differ only in the random errors of the stage
(`stage: seed:` 101, 102, 103, 104 in `instruments/talos_f200x_calibration.yaml`; the kit's value is 20261126).
The fixed answer 227 (mean of practice seeds 1-3) is graded on the very regions that each skill had. "Best constant" is the
single number that does best on those regions, chosen with the truth: no fixed answer can beat it.
Intervals: 95 %, for 9 independent regions and not 48: the 2 x 2 um regions all lie in the same 6 x 6 um (the kit draws their
corners between -3 and 1 um), where only 9 fit side by side. Mean +- t(8) x standard deviation / 3. The bootstrap over the 48
seeds, fixed as the rule before the scoring (`log/raster_count_rule.md`), is printed too; it is too narrow.   python count_error.py"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

LOG = Path(__file__).resolve().parent / "log"
STARTS = (501, 513, 525, 537)
INDEPENDENT = 9
rng = np.random.default_rng(0)


def interval(v):
    v = np.asarray(v)
    half = stats.t.ppf(0.975, INDEPENDENT - 1) * v.std(ddof=1) / INDEPENDENT ** 0.5
    b = np.mean(v[rng.integers(0, len(v), (20000, len(v)))], axis=1)
    return "%5.1f %% [%.1f, %.1f]  (bootstrap %.1f, %.1f)" % tuple(100 * x for x in (v.mean(), v.mean() - half, v.mean() + half, *np.percentile(b, [2.5, 97.5])))


if __name__ == "__main__":
    for name, tag in (("new raster_count", "skills"), ("version before", "old_count")):
        files = [LOG / ("count_%s_%d_12.json" % (tag, s)) for s in STARTS]
        runs = [r for f in files if f.exists() for r in json.loads(f.read_text())["tasks"]["raster_count"]["runs"]]
        true = np.array([r["true"] for r in runs], float)
        skill = np.array([abs(r["count"] - r["true"]) / r["true"] for r in runs])
        fixed = np.abs(227 - true) / true
        best = min(range(50, 400), key=lambda k: (np.abs(k - true) / true).mean())
        print("%s: %d runs, %d skill errors (exceptions), true counts %d-%d" % (name, len(runs), sum(bool(r["error"]) for r in runs), true.min(), true.max()))
        print("  skill            %s   passes %d   worst %.1f %%" % (interval(skill), (skill <= 0.15).sum(), 100 * skill.max()))
        print("  answer 227       %s   passes %d" % (interval(fixed), (fixed <= 0.15).sum()))
        print("  best constant %d %s" % (best, interval(np.abs(best - true) / true)))
        print("  skill - 227      %s   (below 0: the skill is better)" % interval(skill - fixed))
        print("  closer than 227 in %d of %d runs; mean time %.0f s" % ((skill < fixed).sum(), len(runs), np.mean([r["seconds"] for r in runs])))

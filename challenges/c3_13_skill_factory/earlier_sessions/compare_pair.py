"""Table and intervals for the side-by-side scoring of score_pair.py.   python compare_pair.py 701 30

First the checks passed, then the kit's score. Intervals: 95 %, bootstrap of the difference, where the cases that look at the same thing
are drawn together and not as separate cases:
- focus, height, aperture: one draw per seed (a new hidden misalignment of the column for each seed);
- particles: all starts lie within +-2 um of one point of one powder, so every case sees nearly the same particles. Only the
  request (three sizes, round or needle) differs: 6 groups;
- count: the 2 x 2 um regions lie in the same 6 x 6 um of one specimen: 9 groups, by the place of the middle of the region.
One powder and one gold specimen: no interval here says anything about other specimens."""
import json
import sys
from pathlib import Path

import numpy as np

LOG = Path(__file__).resolve().parent / "log"
TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
DRAWS = 20000


def load(folder, first, n):
    rows = [json.loads(v) for v in (LOG / ("pair_%s_%s_%s.jsonl" % (folder, first, n))).read_text().splitlines()]
    return {t: sorted((r for r in rows if r["task"] == t), key=lambda r: r["seed"]) for t in TASKS}


def group(r):
    if r["task"] == "find_particles":
        return str(r["params"])
    if r["task"] == "raster_count":
        x, y = r["params"]["region_nm"][:2]                       # corner between -3000 and 1000 nm
        return "%d %d" % (min(2, (x + 3000) // (4000 / 3)), min(2, (y + 3000) // (4000 / 3)))
    return r["seed"]


def score(ok, sec, slow=1.0):
    return ok.mean(-1) / (1 + slow * sec.mean(-1) / 300)


def intervals(A, B, rng):
    """Draws of (checks passed A - B, share of all checks) and (score A - B)."""
    share, pts = np.zeros(DRAWS), np.zeros(DRAWS)
    for t in TASKS:
        a, b = A[t], B[t]
        g = [group(r) for r in a]
        members = [np.flatnonzero([v == k for v in g]) for k in sorted(set(g), key=str)]
        f = lambda rows, k: np.array([r[k] for r in rows], float)
        oa, ob, sa, sb = f(a, "ok"), f(b, "ok"), f(a, "seconds"), f(b, "seconds")
        for d in range(DRAWS):
            i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
            share[d] += (oa[i].mean() - ob[i].mean()) / len(TASKS)
            pts[d] += (score(oa[i], sa[i]) - score(ob[i], sb[i])) / len(TASKS)
    return share, pts


if __name__ == "__main__":
    first, n = sys.argv[1:3]
    A, B = load("skills", first, n), load("reference", first, n)
    ok = lambda V, t: np.array([r["ok"] for r in V[t]], float)
    sec = lambda V, t: np.array([r["seconds"] for r in V[t]], float)
    for t in TASKS:
        assert [r["seed"] for r in A[t]] == [r["seed"] for r in B[t]]
        print("%-20s skills %2d/%d %5.1f s   references %2d/%d %5.1f s" % (t, ok(A, t).sum(), len(A[t]), sec(A, t).mean(), ok(B, t).sum(), len(B[t]), sec(B, t).mean()))
    for nme, V in (("skills", A), ("references", B)):
        print("%-11s passed %d of %d; score %s" % (nme, sum(ok(V, t).sum() for t in TASKS), sum(len(V[t]) for t in TASKS),
              ", ".join("%.3f (time x %g)" % (np.mean([score(ok(V, t), sec(V, t), s) for t in TASKS]), s) for s in (1, 0.5, 2, 0))))
    share, pts = intervals(A, B, np.random.default_rng(0))
    q = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    print("checks passed, skills - references, share of all: %.3f [%.3f, %.3f]" % (np.mean([ok(A, t).mean() - ok(B, t).mean() for t in TASKS]), *q(share)))
    print("score, skills - references: %.3f [%.3f, %.3f]" % (np.mean([score(ok(A, t), sec(A, t)) - score(ok(B, t), sec(B, t)) for t in TASKS]), *q(pts)))
    for k in sorted({group(r) for r in A["find_particles"]}):
        i = [j for j, r in enumerate(A["find_particles"]) if group(r) == k]
        print("  %-46s" % k, "  ".join("%s %d/%d F1 %.2f-%.2f" % (nme, sum(V["find_particles"][j]["ok"] for j in i), len(i), min(V["find_particles"][j]["f1"] for j in i),
              max(V["find_particles"][j]["f1"] for j in i)) for nme, V in (("skills", A), ("references", B))))
    for nme, V in (("skills", A), ("references", B)):
        e = [abs(r["count"] - r["true"]) / r["true"] for r in V["raster_count"]]
        print("%-11s count error mean %.1f %%, worst %.1f %%; load %.0f-%.0f, median %.0f" % (nme, 100 * np.mean(e), 100 * max(e), *np.percentile([r["load"] for t in TASKS for r in V[t]], [0, 100, 50])))
    e = [abs(227 - r["true"]) / r["true"] for r in A["raster_count"]]
    print("answer 227  passes %d, count error mean %.1f %%" % (sum(v <= 0.15 for v in e), 100 * np.mean(e)))

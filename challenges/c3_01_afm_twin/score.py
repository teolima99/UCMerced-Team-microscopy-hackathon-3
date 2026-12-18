"""The organisers' score, from the scans of scan_again.py (every pixel kept).   python score.py collect DIR (pixels -> results/scores.json) | python score.py (tables)
push    largest MaxForce of the image in nN, without the first point of each line (position 0 of the trace; the retrace starts at the other end, so there the last position)
pull    largest -MinForce, same points (our addition, not part of their rules)
error   height minus true surface, both directions apart, after a plane fit: RMS over the whole image, mean of trace and retrace, in nm"""
import json, pathlib, sys
import numpy as np
from control import OUT
F = OUT / "scores.json"


def plane_rms(d):
    """RMS over the whole image of a height difference after a plane fit."""
    y, x = np.mgrid[:d.shape[0], :d.shape[1]]; G = np.c_[x.ravel(), y.ravel(), np.ones(d.size)]; return float(np.sqrt(np.mean((d.ravel() - G @ np.linalg.lstsq(G, d.ravel(), rcond=None)[0]) ** 2)))


def score(d):
    m, g = d["MaxForce"] * 1e9, -d["MinForce"] * 1e9; cut = lambda a: np.concatenate([a[:, 0, 1:].ravel(), a[:, 1, :-1].ravel()]); e = (d["Height"] - d["Truth"]) * 1e9
    return dict(push=float(max(cut(m).max(), 0)), push_all_points=float(max(m.max(), 0)), push_both_ends_cut=float(max(m[:, :, 1:-1].max(), 0)), pull=float(cut(g).max()), push_middle=float(np.median(m)), mean_force=float(np.median(d["NormMean"]) * 1e9), error=float(np.mean([plane_rms(e[:, i]) for i in (0, 1)])), attractive=float(np.mean(d["Phase"] > 90)), lines=len(m), **{k: v for k, v in json.loads(str(d["settings"])).items()})


def collect(folder):
    R = {}
    for f in sorted(pathlib.Path(folder).glob("*.npz")): R[f.stem] = score(np.load(f))
    json.dump(R, open(F, "w"), indent=0); print(len(R), "scans")


def report():
    from scipy.stats import wilcoxon
    R = {}
    for n, r in json.load(open(F)).items(): probe, k, arm = n.split("_", 2); R[probe, int(k), arm] = r
    med = lambda a: f"{np.median(a):.3g} [{min(a):.3g}, {max(a):.3g}]"; K = lambda probe, *arms: sorted({k for p, k, a in R if p == probe and all((p, k, b) in R for b in arms)})

    def table(title, probe, ks, arms):
        print(f"\n{title}: samples {ks}")
        for a in arms: q = [R[probe, k, a] for k in ks]; v = lambda c: [r[c] for r in q]; print(f"  {a:10s} push {med(v('push')):20s} under 5 nN {sum(x < 5 for x in v('push'))}/{len(q)} | all points {med(v('push_all_points')):20s} | pull {med(v('pull')):18s} | error {med(v('error')):20s} nm | rate {np.median(v('rate')):.3g} Hz | attractive {100 * min(v('attractive')):.1f} % at least")
        for a in arms[:-1]:
            for c in ("push", "pull", "error"): x, y = (np.array([R[probe, k, b][c] for k in ks]) for b in (arms[-1], a)); print(f"    {arms[-1]} against {a}, {c}: median difference {np.median(x - y):+.2f}, median ratio {np.median(x / np.maximum(y, 1e-9)):.2f}, lower on {int((x < y).sum())} of {len(ks)}, p {wilcoxon(x, y).pvalue if np.any(x != y) else 1:.3f}")
    clean = [k for k in K("AC240", "default", "fixed") if k in (8, 9, 10, 11, 12, 13, 14, 26, 27, 28)]; table("task 1, never seen before the setting was fixed", "AC240", clean, ("default", "fixed"))
    both = [k for k in K("AC240", "default", "published", "task1", "fixed")]
    if both: table("task 1, all arms", "AC240", both, ("default", "published", "task1", "fixed"))
    t3 = K("AC240", "slow", "task3")
    if t3: table("task 3, 32 lines", "AC240", t3, ("slow", "task3")); print("   rate per sample:", {k: round(R["AC240", k, "task3"]["rate"], 1) for k in t3}, "\n   error, fast / slow:", {k: round(R["AC240", k, "task3"]["error"] / R["AC240", k, "slow"]["error"], 2) for k in t3})
    new = [k for k in K("AC240", "slow", "fast5", "fast10") if k in (16, 17, 18, 19, 30, 31, 32, 33)]
    if new:
        table("task 3, samples never used before, one fast fixed setting", "AC240", new, ("slow", "fast10", "fast5")); found = [k for k in new if ("AC240", k, "search3") in R]
        if len(found) > 2: table("the same, where our search found a setting", "AC240", found, ("slow", "fast5", "search3")); print("   rate per sample:", {k: round(R["AC240", k, "search3"]["rate"], 1) for k in found})
    for p in ("AC160", "NCH", "AC55"):
        if K(p, "fixed", "scaled55"): table(p, p, K(p, "fixed", "scaled55"), ("fixed", "scaled55"))


if __name__ == "__main__": collect(sys.argv[2]) if sys.argv[1:2] == ["collect"] else report()

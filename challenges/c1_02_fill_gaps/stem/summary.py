"""Tables from results/*.jsonl. Mean over images; the 95 % interval redraws specimen sessions, not images.
python summary.py > results/summary.txt"""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [r for f in sorted(glob.glob(f"{HERE}/results/*.jsonl")) for r in map(json.loads, open(f)) if "error" not in r]
NAME = dict(linear="straight interpolation", cubic="cubic", biharmonic="biharmonic", dictionary="dictionary", net="SICM network", gp="Gaussian process", gauss="blur", raw="as measured", fourier="Fourier shrinkage")


def get(part="test", **k):
    return [r for r in rows if r["part"] == part and all(r[a] == b for a, b in k.items())]


def lattice(v):
    return [r for r in v if r["half_f1"] >= .8 and r["what"] != "atoms"]


def mean(v, key, boot=0, other=None, unit=lambda s: s):
    """Mean of key over the images, with interval; with `other`, mean of the difference v - other on the same images.
    unit: what is redrawn, the session as it is, or its material only (session without the date)."""
    f = (lambda r: r.get(key)) if isinstance(key, str) else key
    d = {r["id"]: (unit(r["session"]), f(r)) for r in v if f(r) is not None}
    if other is not None:
        o = {r["id"]: f(r) for r in other if f(r) is not None}
        d = {i: (s, x - o[i]) for i, (s, x) in d.items() if i in o}
    if not d:
        return (np.nan,) * 3 if boot else np.nan
    s = sorted({a for a, _ in d.values()})
    g = [np.array([x for a, x in d.values() if a == t]) for t in s]
    m = float(np.concatenate(g).mean())
    if not boot:
        return m
    rng = np.random.default_rng(0)
    b = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(boot)]
    return m, *np.percentile(b, [2.5, 97.5])


def table(title, conds, keys, pick=lattice):
    print(f"\n## {title}")
    print("scan       share method                  n  " + "  ".join(f"{k if isinstance(k, str) else k.__name__:>12s}" for k in keys))
    for c in conds:
        v = pick(get(**c))
        if v:
            print(f"{c['scan']:9s} {c['share']:6.3f} {NAME[c['method']]:22s} {len(v):2d}  " + "  ".join(f"{mean(v, k):12.3f}" for k in keys))


def pitch_pm(r):
    return r["px"] / r["share"]


def worst_repeat(r):
    v = [abs(t) for t in r.get("repeat_change", []) if t is not None]
    return max(v) if v else None


def repeat_lost(r):
    return None if "repeat_change" not in r else float(any(t is None for t in r["repeat_change"]))


if __name__ == "__main__":
    SH = [.5, .333, .25, .167, .125, .1, .0625]
    L = lattice(get(arm="lines", scan="regular", share=.25, method="linear"))
    print("Images with a repeatable column finder:", len(L), "from", len({r["session"] for r in L}), "sessions; left out:",
          sorted({r["id"] for r in get(arm="lines") if r["what"] != "atoms"} - {r["id"] for r in L}))
    print("Error floor of one full scan, pm:", round(np.mean([r["floor"] for r in L]), 1))
    S = ["found", "invented", "f1", "err_median", "err_rms", "spot_error", worst_repeat, repeat_lost]
    M = ["linear", "cubic", "biharmonic", "dictionary", "net", "gp"]
    table("Structure, lattice and particle images", [dict(arm="lines", scan=k, share=f, method=n) for k in ("regular", "jittered") for f in SH for n in M], S)
    table("Other scans", [dict(arm="lines", scan=k, share=f, method=n) for k in ("random", "linehop", "pixels") for f in (.25, .125, .0625) for n in ("biharmonic", "gp")], S)
    table("Pixel scores, all images", [dict(arm="lines", scan=k, share=f, method=n) for k in ("regular", "jittered") for f in SH for n in M],
          ["rmse", "psnr", "ssim", "corr"], pick=list)
    V = ["vac_found", "vac_false", "vac_auc", "vac_n"]
    table("Half vacancies planted, other scans", [dict(arm="lines", scan=k, share=f, method=n) for k in ("random", "linehop", "pixels") for f in (.25, .125, .0625) for n in ("biharmonic", "gp")], V)
    table("Half vacancies planted", [dict(arm="lines", scan=k, share=f, method=n) for k in ("regular", "jittered") for f in SH for n in M] +
          [dict(arm="dose", scan="full", share=f, method=n) for f in [1.] + SH for n in ("raw", "gp")], V)
    atoms = lambda v: [r for r in v if r["what"] == "atoms" and r["half_f1"] >= .8] 
    allatoms = lambda v: [r for r in v if r["what"] == "atoms"]
    for t, p in (("Isolated atoms, all images", allatoms), ("Isolated atoms, repeatable images only", atoms)):
        table(t, [dict(arm="lines", scan=k, share=f, method=n) for k in ("regular", "jittered", "linehop") for f in SH for n in M] +
              [dict(arm="dose", scan="full", share=f, method=n) for f in [1.] + SH for n in ("raw", "gp")], ["found", "invented", "f1", "err_median", "n"], pick=p)
    part = lambda v: [r for r in v if r["what"] == "particle"]
    table("Particles: outline", [dict(arm="lines", scan="regular", share=f, method=n) for f in SH for n in ("linear", "gp")], ["area_change", "dice"], pick=part)
    table("Equal dose: every line, share of the dwell time", [dict(arm="dose", scan="full", share=f, method=n) for f in [1.] + SH for n in ("raw", "gauss", "dictionary", "gp")], S)
    table("Truth from other electrons (half dose each)", [dict(arm="split", scan=k, share=f, method=n) for f in (.5, .25, .125) for k in ("regular", "jittered", "full") for n in ("linear", "raw", "gp")], S)
    table("Does the Gaussian process know where it is wrong?", [dict(arm="lines", scan=k, share=f, method="gp") for k in ("regular", "jittered") for f in SH],
          ["wrong", "wrong_sure", "wrong_unsure", "doubt_auc", "sd_auc", "distance_auc", "expected_err", "actual_err", "inside90"])
    table("Hidden half vacancies: does one of 16 possible images of the Gaussian process still show them?", [dict(arm="hidden", scan=k, share=f, method="gp") for k in ("jittered", "linehop") for f in (.25, .125, .0625)],
          ["vac_found", "vac_false", "hidden_n", "hidden_possible", "intact_possible", "vac_auc", "vac_auc_draws"])
    print("\n## Differences on the same images, with 95 % interval over specimen sessions")
    for k in ("regular", "jittered"):
        for f in SH:
            g = lattice(get(arm="lines", scan=k, share=f, method="gp"))
            for n in ("linear", "biharmonic", "dictionary"):
                o = lattice(get(arm="lines", scan=k, share=f, method=n))
                print(f"{k:9s} {f:6.3f} GP - {NAME[n]:22s} F1 {'%+.3f [%+.3f, %+.3f]' % mean(g, 'f1', 2000, o)}   error pm {'%+.2f [%+.2f, %+.2f]' % mean(g, 'err_median', 2000, o)}")
    for f in SH:
        for a, n in (("linear", "raw"), ("gp", "gp")):
            o = lattice(get(arm="dose", scan="full", share=f, method=n))
            g = lattice(get(arm="lines", scan="regular", share=f, method=a))
            print(f"equal dose {f:6.3f}: lines {NAME[a]} - all lines {NAME[n]}: F1 {'%+.3f [%+.3f, %+.3f]' % mean(g, 'f1', 2000, o)}   error pm {'%+.2f [%+.2f, %+.2f]' % mean(g, 'err_median', 2000, o)}")
    print("\n## Our scan and fill (Gaussian process) against the others; + = ours higher. vac = half vacancies, atoms = isolated atoms")
    G = lambda scan, f, n: get(arm="dose" if scan == "full" else "lines", scan=scan, share=f, method=n)
    for f in SH:
        for sc in ("jittered", "linehop"):
            for sc2, n2 in (("regular", "linear"), ("regular", "biharmonic"), ("linehop", "biharmonic"), ("full", "raw"), ("full", "gp")):
                g, o = lattice(G(sc, f, "gp")), lattice(G(sc2, f, n2))
                if not g or not o:
                    continue
                ga, oa = [[r for r in G(*c) if r["what"] == "atoms"] for c in ((sc, f, "gp"), (sc2, f, n2))]
                print(f"{f:6.3f} {sc:8s} GP - {sc2:8s} {NAME[n2]:22s} F1 {'%+.3f [%+.3f, %+.3f]' % mean(g, 'f1', 2000, o)}  error pm {'%+.1f [%+.1f, %+.1f]' % mean(g, 'err_median', 2000, o)}"
                      f"  vac found {'%+.2f [%+.2f, %+.2f]' % mean(G(sc, f, 'gp'), 'vac_found', 2000, G(sc2, f, n2))} false {'%+.3f [%+.3f, %+.3f]' % mean(G(sc, f, 'gp'), 'vac_false', 2000, G(sc2, f, n2))}"
                      f" AUC {'%+.3f [%+.3f, %+.3f]' % mean(G(sc, f, 'gp'), 'vac_auc', 2000, G(sc2, f, n2))}  atoms F1 {mean(ga, 'f1', 0, oa):+.2f}")
    print("\n## F1 with interval")
    for k in ("regular", "jittered"):
        for f in SH:
            print(k, f, *(f"{NAME[n]} {'%.3f [%.3f, %.3f]' % mean(lattice(get(arm='lines', scan=k, share=f, method=n)), 'f1', 2000)};" for n in ("linear", "gp")))
    print("\n## F1 against the distance between lines (regular lines, all shares)")
    e = [0, 40, 60, 80, 100, 130, 170, 400]
    for a, b in zip(e[:-1], e[1:]):
        out = []
        for n in ("linear", "biharmonic", "gp"):
            v = [r for r in lattice(get(arm="lines", scan="regular", method=n)) if a <= pitch_pm(r) < b]
            out.append(f"{NAME[n]} F1 {np.mean([r['f1'] for r in v]):.3f} worst {min(r['f1'] for r in v):.2f} error {np.mean([r['err_median'] for r in v]):.1f} pm" if v else "-")
        print(f"{a:3d}-{b:3d} pm  cases {len(v):3d}  " + " | ".join(out))

    print("\n## CHECK: sessions never used before, everything frozen (part fresh), next to the first test")
    C = [("regular", "linear"), ("regular", "biharmonic"), ("regular", "fourier"), ("jittered", "linear"), ("jittered", "fourier"), ("jittered", "gp"), ("linehop", "biharmonic"), ("linehop", "fourier"),
         ("linehop", "gp"), ("full", "raw"), ("full", "gp")]
    A = ("f1", "err_median", "vac_found", "vac_false", "vac_auc")

    def some(p, sc, n, f):
        """Cases of one share, or (f = None) for each image the mean of its cases with 100-170 pm between lines."""
        v = lattice(get(p, arm="dose" if sc == "full" else "lines", scan=sc, method=n))
        if f:
            return [r for r in v if r["share"] == f]
        v = [r for r in v if r["share"] in (.25, .125, .0625) and 100 <= pitch_pm(r) < 170]
        out = []
        for i in sorted({r["id"] for r in v}):
            q = [r for r in v if r["id"] == i]
            out.append(dict(q[0], **{a: (lambda z: float(np.mean(z)) if z else None)([r[a] for r in q if r.get(a) is not None]) for a in A}))
        return out

    for p in ("test", "fresh"):
        for f in (.25, .125, .0625, None):
            print(f"\n{p}, " + (f"share {f}" if f else "lines 100-170 pm apart"))
            ours = some(p, "jittered", "gp", f)
            for sc, n in C:
                v = some(p, sc, n, f)
                if not v:
                    continue
                o = {r["id"]: r["f1"] for r in v}
                print(f"  {sc:9s}{NAME[n]:22s} n {len(v):2d}/{len({r['session'] for r in v}):2d} sessions  F1 {mean(v, 'f1'):.3f}  error {mean(v, 'err_median'):4.1f} pm  weak: seen {mean(v, 'vac_found'):.2f} false {mean(v, 'vac_false'):.3f} AUC {mean(v, 'vac_auc'):.2f}"
                      + ("" if (sc, n) == ("jittered", "gp") else
                         f" | uneven GP minus this: F1 {'%+.3f [%+.3f, %+.3f]' % mean(ours, 'f1', 2000, v)}, redrawn by material {'[%+.3f, %+.3f]' % mean(ours, 'f1', 2000, v, lambda s: s[11:])[1:]}, higher in {sum(r['f1'] > o[r['id']] for r in ours)};"
                         f" seen {'%+.2f [%+.2f, %+.2f]' % mean(ours, 'vac_found', 2000, v)}"))

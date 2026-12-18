"""The nine real fields of view: reproducibility, what the SDM channels add, grain sizes of the three films.
python real.py OUT_FOLDER"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import ttest_ind

from channels import edges, height_watershed
from data import FILMS, load_all
from metrics import NM, boundary_f1, diameters, grain_f1, mean_diameter
from net import SEEDS, load, predict, to_grains
from simulate import normalise

USE = {"height": (0,), "amplitude": (2,), "phase": (3,), "amplitude+phase": (2, 3), "height+amplitude": (0, 2), "height+phase": (0, 3), "height+amplitude+phase": (0, 2, 3)}
BEST = "height+amplitude+phase"


def half(z, first):
    """Every second scan line, the others interpolated: two images of the same grains with separate noise."""
    y = z.copy()
    for i in range(1 - first, len(z), 2):
        y[i] = 0.5 * (z[abs(i - 1)] + z[i + 1 if i + 1 < len(z) else i - 1])
    return y


def shift(a, rng):
    return np.roll(a, rng.integers(30, 226, 2), (0, 1))


def new_boundaries(sdm, height, h, rng, n=200):
    """Boundaries seen by the SDM channels at least 4 pixels from every boundary of the height map: is the surface lower
    there than at other points equally far from the height boundaries? Null: the same SDM boundaries shifted at random."""
    far = ndi.distance_transform_edt(~edges(height))
    g = ndi.gaussian_filter(h, 1.0)
    curv = ndi.laplace(g) / ndi.laplace(g).std()             # positive in a groove

    def stat(e):
        m = e & (far >= 4)
        return curv[m].mean() if m.sum() > 20 else np.nan
    e = edges(sdm)
    null = [stat(shift(e, rng)) for _ in range(n)]
    return dict(share=float((e & (far >= 4)).sum() / e.sum()), share_null=float(np.mean([(shift(e, rng) & (far >= 4)).sum() / e.sum() for _ in range(50)])),
                groove=float(stat(e)), null=float(np.nanmean(null)), z=float((stat(e) - np.nanmean(null)) / np.nanstd(null)))


def acf_length(h):
    """Radius (nm) where the autocorrelation of the height falls to 1/2: a size scale without any segmentation."""
    z = h - ndi.gaussian_filter(h, 25)
    z = (z - z.mean()) * np.outer(np.hanning(len(z)), np.hanning(len(z)))
    a = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(z)) ** 2).real)
    y, x = np.indices(a.shape) - 128
    r = np.hypot(x, y)
    prof = np.array([a[(r >= k - 0.5) & (r < k + 0.5)].mean() for k in range(30)]) / a.max()
    k = int(np.argmax(prof < 0.5))
    return float((k - 1 + (prof[k - 1] - 0.5) / (prof[k - 1] - prof[k])) * NM)


if __name__ == "__main__":
    out = sys.argv[1]
    rng = np.random.default_rng(0)
    nets = load([f"{out}/net{s}.pt" for s in SEEDS])
    par = json.load(open(f"{out}/params.json"))
    data = load_all()
    keys = list(data)
    raw = np.stack([np.stack([v["height"], 0 * v["height"], v["amplitude"], v["phase"]]) for v in data.values()])
    fill = raw.copy()
    fill[:, 1] = raw[:, 0]                                   # there is no error signal: the slot is never used
    prep = lambda f: np.stack([normalise(np.stack([f(z) for z in im])) for im in fill])
    full, ev, od = prep(lambda z: z), prep(lambda z: half(z, 0)), prep(lambda z: half(z, 1))
    segs, rep = {}, {}
    for name, (f) in [("baseline", None)] + list(USE.items()):
        if f is None:
            s = [[height_watershed(x[0], *par["baseline"]) for x in v] for v in (full, ev, od)]
        else:
            s = [[to_grains(p, par[name]) for p in predict(nets, v, f)] for v in (full, ev, od)]
        segs[name] = s[0]
        g = [grain_f1(a, b) for a, b in zip(s[1], s[2])]
        g0 = [grain_f1(a, shift(b, rng)) for a, b in zip(s[1], s[2])]
        rep[name] = dict(odd_even_grain_f1=g, shifted=g0)
        print(f"{name:24s} even against odd lines: grain F1 {np.mean(g):.2f} (by film {[round(float(np.mean(g[i:i + 3])), 2) for i in (0, 3, 6)]}), shifted {np.mean(g0):.2f}; grains {[int(x.max()) for x in s[0]]}")
    res = {"repeat": rep, "agree": {}, "new": {}, "sizes": {}, "acf": {}}
    for ch in ("amplitude", "phase", "amplitude+phase"):
        a = [grain_f1(x, y) for x, y in zip(segs["height"], segs[ch])]
        n = [np.mean([grain_f1(x, shift(y, rng)) for _ in range(10)]) for x, y in zip(segs["height"], segs[ch])]
        b = [boundary_f1(x, y) for x, y in zip(segs["height"], segs[ch])]
        bn = [np.mean([boundary_f1(x, shift(y, rng)) for _ in range(10)]) for x, y in zip(segs["height"], segs[ch])]
        res["agree"][ch] = dict(grain=a, grain_null=n, boundary=b, boundary_null=bn)
        for i, f in enumerate(FILMS):
            s = slice(3 * i, 3 * i + 3)
            print(f"height against {ch:16s} {f:5s} grain F1 {np.mean(a[s]):.2f} (shifted {np.mean(n[s]):.2f}), boundary F1 {np.mean(b[s]):.2f} (shifted {np.mean(bn[s]):.2f})")
    for k, a, b, v in zip(keys, segs["amplitude+phase"], segs["height"], raw):
        res["new"][f"{k[0]}{k[1]}"] = r = new_boundaries(a, b, v[0], rng)
        print(k, "SDM boundaries far from height boundaries: %.0f %% (shifted %.0f %%); groove there %+.2f, null %+.2f, z %+.1f" % (100 * r["share"], 100 * r["share_null"], r["groove"], r["null"], r["z"]))
    for name in segs:
        m = np.array([mean_diameter(l) for l in segs[name]]).reshape(3, 3)
        res["sizes"][name] = m.tolist()
        t = {f"{FILMS[i]}-{FILMS[j]}": [float(m[i].mean() - m[j].mean()), float(ttest_ind(m[i], m[j], equal_var=False).pvalue)] for i, j in ((0, 1), (0, 2), (1, 2))}
        print(f"{name:24s} mean diameter nm " + "  ".join(f"{f} {x.mean():.1f} +- {x.std(ddof=1) / np.sqrt(3):.1f}" for f, x in zip(FILMS, m)), {k: (round(a, 1), round(p, 3)) for k, (a, p) in t.items()})
    from scipy.stats import t as student
    print("size distributions (number of grains, border-corrected): 10 / 50 / 90 % of the diameter in nm, mean +- s.e. over three fields")
    for name in ("baseline", "height", BEST):
        m = np.array(res["sizes"][name])
        for i, f in enumerate(FILMS):
            q = []
            for lab in segs[name][3 * i:3 * i + 3]:
                d, w = diameters(lab)
                o = np.argsort(d)
                q.append(np.interp([0.1, 0.5, 0.9], (np.cumsum(w[o]) - w[o] / 2) / w.sum(), d[o]))
            q = np.array(q)
            print(f"   {name:24s} {f:5s}", " / ".join(f"{a:.1f} +- {b:.1f}" for a, b in zip(q.mean(0), q.std(0, ddof=1) / np.sqrt(3))))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            va, vb = m[i].var(ddof=1) / 3, m[j].var(ddof=1) / 3
            h = student.ppf(0.975, (va + vb) ** 2 / (va ** 2 / 2 + vb ** 2 / 2)) * np.sqrt(va + vb)
            print(f"   {name:24s} {FILMS[i]} - {FILMS[j]}: {m[i].mean() - m[j].mean():+.1f} nm, 95 % interval +- {h:.1f}")
    acf = np.array([acf_length(v[0]) for v in raw]).reshape(3, 3)
    res["acf"] = acf.tolist()
    print("autocorrelation radius of the height, nm", dict(zip(FILMS, acf.round(2).tolist())))
    np.savez_compressed(f"{out}/real_grains.npz", keys=np.array([f"{a}{b}" for a, b in keys]), **{k.replace("+", "_"): np.array(v) for k, v in segs.items()})
    json.dump(res, open(f"{out}/real.json", "w"), indent=1)

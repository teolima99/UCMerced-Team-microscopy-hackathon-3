"""Removes part of every scan, fills it, measures the structure. One line of JSON per case.
python run.py PART OUT.jsonl PROCESSES [all|gp|rest]      PART = tune, test, dose, split, hidden, fourier, fresh (see cases()); cases already in OUT are skipped"""
import itertools, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage as ndi
import torch
torch.set_num_threads(1)
import fill, images, masks, measure as me
from skimage.metrics import structural_similarity

SHARES = [.5, .333, .25, .167, .125, .1, .0625]
GP = dict(win=512, rounds=15, corr=70, prior=1.)
DICT = dict(patch=12, keep=3)
METHODS = dict(raw=lambda y, m, px: y, gauss=fill.gauss, linear=fill.linear, cubic=fill.cubic, biharmonic=fill.biharmonic, net=fill.sicm_net, fourier=fill.fourier,
               dictionary=lambda y, m, px, **k: fill.dictionary(y, m, px, **{**DICT, **k}),
               gp=lambda y, m, px, **k: fill.lattice_gp(y, m, px, **{**GP, **k}))


def auc(score, wrong):
    """Chance that a wrong item has the higher score than a right one."""
    s, w = np.asarray(score, float), np.asarray(wrong, bool)
    k = np.isfinite(s)
    s, w = s[k], w[k]
    if w.sum() < 3 or (~w).sum() < 3:
        return None
    from scipy.stats import rankdata
    return float((rankdata(s)[w].sum() - w.sum() * (w.sum() + 1) / 2) / (w.sum() * (~w).sum()))


_cache = {}


def scene(x):
    """Full scan with planted half vacancies, and everything that is read from it."""
    if x["id"] in _cache:
        return _cache[x["id"]]
    a, px, noise = images.load(x)
    kind = "atoms" if x["kind"] == "atoms" else "lattice"
    level = 2.5 * me.spot_noise(noise[0] * np.median(a) + noise[1], px)
    rng = np.random.default_rng(x["id"])
    h = images.thin(a, noise, .5, rng)
    if kind == "atoms":
        level = me.columns(a, px, kind)[2]
    p, q = (me.columns(z, px, kind, level)[0] for z in (h, 2 * a - h))
    i, _, d = me.match(p, q, px)
    half = 2 * len(i) / max(1, len(p) + len(q))
    s = dict(px=px, noise=noise, kind=kind, level=level, half_f1=half, floor=float(np.sqrt(np.mean(d ** 2)) / 2) if len(d) else None, vec=None, planted=None, full=a)
    sites = me.columns(a, px, kind, level)[0]
    if x["kind"] == "lattice":
        s["vec"] = me.lattice(a, px)
        if s["vec"] is not None:
            a, s["planted"] = me.plant(a, px, rng, level)
            s["sites"] = sites
            s["is_planted"] = np.array([len(s["planted"]) and np.hypot(*(s["planted"] - c).T).min() < 1 for c in sites], bool)
    s["a"], s["ref"] = a, me.columns(a, px, kind, level)[0]
    _cache.clear(); _cache[x["id"]] = s
    return s


def structure(b, s, truth=None):
    """Everything that is compared between a picture b and the full scan."""
    px, a = s["px"], s["a"] if truth is None else truth
    ref = s["ref"] if truth is None else me.columns(a, px, s["kind"], s["level"])[0]
    got = me.columns(b, px, s["kind"], s["level"])[0]
    if s["planted"] is not None and len(s["planted"]):
        far = lambda p: np.array([np.hypot(*(s["planted"] - c).T).min() * px > 60 for c in p], bool)
        ref, got = ref[far(ref)] if len(ref) else ref, got[far(got)] if len(got) else got
    i, j, d = me.match(ref, got, px)
    o = dict(n=len(ref), found=len(i) / max(1, len(ref)), invented=1 - len(i) / max(1, len(got)), f1=2 * len(i) / max(1, len(ref) + len(got)),
             err_median=float(np.median(d)) if len(d) else None, err_rms=float(np.sqrt(np.mean(d ** 2))) if len(d) else None)
    g, h = me.spots(b, px), me.spots(a, px)
    o["spot_error"] = float(np.sqrt(np.mean((g - h) ** 2)) / h.std())
    if s["vec"] is not None:
        u, v = me.repeat(a, px, s["vec"]), me.repeat(b, px, s["vec"])
        o["repeat_change"] = [None if not np.isfinite(t) else float(t) for t in 100 * (np.hypot(*v.T) / np.hypot(*u.T) - 1)]
        dim = me.dimness(b, px, s["sites"], s["vec"])
        k, y = np.isfinite(dim), s["is_planted"]
        if (k & y).sum():
            o.update(vac_found=float((dim[k & y] > .25).mean()), vac_false=float((dim[k & ~y] > .25).mean()), vac_auc=auc(dim, y), vac_n=int((k & y).sum()))
    return o, got


def case(c):
    x, kind, share, method, opt, arm = c
    t = time.time()
    s = scene(x)
    px, a, truth = s["px"], s["a"], None
    o = dict(id=x["id"], part=x["split"], what=x["kind"], session=x["session"], px=px, half_f1=s["half_f1"], floor=s["floor"], scan=kind, share=share, method=method, opt=opt, arm=arm)
    y = a
    if arm == "split":                                     # truth from electrons that the filling never saw
        y = images.thin(a, s["noise"], .5, np.random.default_rng(x["id"] + 1))
        truth = 2 * a - y
    if kind == "full":
        m = np.ones(a.shape, bool)
        y = images.thin(y, s["noise"], share, np.random.default_rng(x["id"] + 2)) if share < 1 else y
    else:
        m = masks.mask(kind, share, seed=x["id"])
    r = METHODS[method](np.where(m, y, 0), m, px, **opt)
    q = r if isinstance(r, dict) else dict(image=r)
    b = q["image"]
    st, got = structure(b, s, truth)
    o.update(st)
    ref_img = a if truth is None else truth
    w = ~m if (~m).any() else m
    z = np.where(m, y, b) if kind != "full" else b          # measured pixels stay as measured in the pixel scores
    e = (z - ref_img)[w]
    o.update(rmse=float(np.sqrt(np.mean(e ** 2))), psnr=float(-10 * np.log10(np.mean(e ** 2) + 1e-12)), corr=float(np.corrcoef(z[w], ref_img[w])[0, 1]),
             ssim=float(structural_similarity(ref_img, z, data_range=1.)))
    if x["kind"] == "particle":
        u, v = me.outline(a, px), me.outline(b, px)
        o.update(area_change=float(100 * (v.sum() / u.sum() - 1)), dice=float(2 * (u & v).sum() / (u.sum() + v.sum())))
    if "sd" in q:
        o.update(noise_learned=float(q["noise"].mean()), solver_rest=q["rest"])
        tot = np.sqrt(q["sd"] ** 2 + q["noise"] ** 2)
        o["inside90"] = float((np.abs(e) < 1.645 * tot[w]).mean())
        if len(q["draws"]) and len(got):
            o.update(confidence(q, got, s, m))
            if s["vec"] is not None:                       # is a planted half vacancy that the picture hides still possible for the method?
                y = s["is_planted"]
                dim = me.dimness(b, px, s["sites"], s["vec"])
                may = np.array([me.dimness(z, px, s["sites"], s["vec"]) > .25 for z in q["draws"]]).mean(0)
                k = np.isfinite(dim)
                hid = k & y & ~(dim > .25)
                o.update(hidden_n=int(hid.sum()), hidden_possible=float((may[hid] > 0).mean()) if hid.any() else None,
                         intact_possible=float((may[k & ~y] > 0).mean()), vac_auc_draws=auc(np.where(k, may, np.nan), y))
    o["seconds"] = time.time() - t
    return o


def confidence(q, got, s, m):
    """Does the method know which of its columns are wrong? Wrong = no real column within 30 pm."""
    px = s["px"]
    i, j, d = me.match(s["ref"], got, px, 30)
    wrong = np.ones(len(got), bool)
    wrong[j] = False
    hit, pos = np.zeros(len(got)), []
    for z in q["draws"]:
        p = me.columns(z, px, s["kind"], s["level"])[0]
        ii, jj, _ = me.match(got, p, px)
        t = np.full((len(got), 2), np.nan)
        t[ii] = p[jj] - got[ii]
        hit[ii] += 1
        pos.append(t)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        spread = np.sqrt(np.nansum(np.nanvar(np.array(pos), 0), 1)) * px
    doubt = spread + 60 * (1 - hit / len(pos))
    row = ndi.distance_transform_edt(~m)
    at = tuple(np.round(got).astype(int).T)
    i, j, d = me.match(s["ref"], got, px)
    k = hit[j] > len(pos) / 2
    order = np.argsort(doubt)
    n = len(order) // 2
    return dict(wrong=float(wrong.mean()), doubt_auc=auc(doubt, wrong), sd_auc=auc(ndi.gaussian_filter(q["sd"], 40 / px)[at], wrong), distance_auc=auc(ndi.gaussian_filter(row, 40 / px)[at], wrong),
                wrong_sure=float(wrong[order[:n]].mean()), wrong_unsure=float(wrong[order[n:]].mean()),
                expected_err=float(np.sqrt(np.mean(spread[j][k] ** 2))) if k.any() else None, actual_err=float(np.sqrt(np.mean(d[k] ** 2))) if k.any() else None)


def cases(part):
    if part == "tune":
        v = [("linear", {}), ("cubic", {}), ("biharmonic", {}), ("gauss", {}), ("net", {})]
        v += [("dictionary", dict(patch=p, keep=k)) for p in (12, 16, 24) for k in (3, 6)]
        v += [("gp", dict(win=w, rounds=r, corr=70, prior=p)) for w, r, p in [(512, 15, 0.), (512, 15, 1.), (512, 15, 4.), (512, 5, 1.), (512, 40, 1.), (256, 15, 1.)]]
        return [(x, k, f, n, o, "lines") for x in images.listing("dev") for k in ("jittered", "regular") for f in (.25, .125) for n, o in v]
    if part == "tune_fourier":
        return [(x, "jittered", f, "fourier", dict(rounds=r, end=e), "lines") for x in images.listing("dev") for f in (.25, .125)
                for r, e in [(200, .15), (200, .35), (200, .7), (200, 1.5), (200, 3.), (60, .35), (60, .7), (600, .35)]]
    if part == "fresh":                                    # images of sessions never used before, everything frozen
        L, F = images.listing("fresh"), (.125, .25, .0625)
        o = [(x, k, f, n, {}, "lines") for f in F for x in L for k in ("regular", "jittered") for n in ("linear", "biharmonic", "dictionary", "net", "fourier")]
        o += [(x, "linehop", f, n, {}, "lines") for f in F for x in L for n in ("biharmonic", "fourier")]
        o += [(x, "full", f, n, {}, "dose") for f in F for x in L for n in ("raw", "dictionary", "gp")]
        return o + [(x, k, f, "gp", dict(draws=16), "lines") for f in F for x in L for k in ("jittered", "linehop")]
    L = images.listing("test")
    if part == "fourier":
        return [(x, k, f, "fourier", {}, "lines") for x in L for k in ("regular", "jittered", "linehop") for f in (.25, .125, .0625)]
    if part == "test":
        o = [(x, k, f, n, {}, "lines") for x in L for k in ("regular", "jittered") for f in SHARES for n in ("linear", "cubic", "biharmonic", "dictionary", "net")]
        o += [(x, k, f, "biharmonic", {}, "lines") for x in L for k in ("random", "linehop", "pixels") for f in (.25, .125, .0625)]
        o += [(x, k, f, "gp", dict(draws=16), "lines") for x in L for k in ("regular", "jittered", "random", "linehop", "pixels") for f in SHARES
              if k in ("regular", "jittered") or f in (.25, .125, .0625)]
        return o
    if part == "hidden":
        return [(x, k, f, "gp", dict(draws=16), "hidden") for x in L if x["kind"] == "lattice" for k in ("jittered", "linehop") for f in (.25, .125, .0625)]
    if part == "dose":
        return [(x, "full", f, n, {}, "dose") for x in L for f in [1.] + SHARES for n in ("raw", "gauss", "dictionary", "gp")]
    if part == "split":
        return [(x, k, f, n, {}, "split") for x in L for f in (.5, .25, .125) for k, n in (("jittered", "linear"), ("jittered", "gp"), ("regular", "linear"), ("regular", "gp"), ("full", "raw"), ("full", "gp"))]


def safe(c):
    try:
        return case(c)
    except Exception as e:
        return dict(id=c[0]["id"], scan=c[1], share=c[2], method=c[3], error=repr(e))


def key(i, scan, share, method, opt, arm):
    return json.dumps([i, scan, share, method, opt, arm], sort_keys=True)


if __name__ == "__main__":
    part, out, n, which = sys.argv[1], sys.argv[2], int(sys.argv[3]), (sys.argv + ["all"])[4]
    done = set()
    if os.path.exists(out):
        done = {key(r["id"], r["scan"], r["share"], r["method"], r["opt"], r["arm"]) for r in map(json.loads, open(out)) if "error" not in r}
    C = [c for c in cases(part) if which == "all" or (c[3] == "gp") == (which == "gp")]
    C = [c for c in C if key(c[0]["id"], *c[1:]) not in done]
    print(len(C), "cases to do", flush=True)
    t = time.time()
    if n > 1:
        import multiprocessing as mp
        rows = mp.get_context("spawn").Pool(n).imap_unordered(safe, C)
    else:
        rows = map(safe, C)
    with open(out, "a") as f:
        for k, r in enumerate(rows):
            f.write(json.dumps(r) + "\n"); f.flush()
            if "error" in r:
                print(r, flush=True)
            if k % 100 == 99:
                print(k + 1, "of", len(C), round(time.time() - t), "s", flush=True)

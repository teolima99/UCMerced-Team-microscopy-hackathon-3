"""All methods on the same images, scored by the same code (matching and distances of evaluate.py and distances.py).
python compare.py make CELLS...            new test images: 10 per crystal of kind `gap` and `moved`                      -> outputs/1.20/new_gap.npz, new_moved.npz
python compare.py pushed WORKERS           the drawn images of planted.py (4 columns pushed)                             -> outputs/1.20/new_pushed.npz
python compare.py nets SET NAME=WEIGHTS... networks (ours, or the organisers' example if the file holds a "config")       -> outputs/1.20/pos_SET.json
python compare.py fits SET WORKERS METHOD...  methods of methods.py                                                     -> the same file
python compare.py table SET                                                                                              SET = test, val, gap, moved, pushed"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from data import *
OUT = ROOT / "outputs/1.20"; SAVED = pathlib.Path(__file__).resolve().parent / "results"      # results/new_crystals* = the new crystals and the positions found in them


def new(s): f = OUT / f"new_{s}.npz"; return SAVED / "new_crystals.npz" if s == "gap" and not f.exists() else f


def found(s): f = OUT / f"pos_{s}.json"; return SAVED / "new_crystals_positions.json" if s == "gap" and not f.exists() else f


def load(s):
    """images (n,256,256) and columns: list of arrays x, y, site, id, layer"""
    if s in ("test", "val", "dev"): S = dict(zip(("dev", "val", "test"), split()))[s]; return np.stack([image(i) for i in S]), [labels(i) for i in S]
    z = np.load(new(s)); return z["I"].astype(np.float64), [l[l[:, 4] > 0] for l in z["L"]]


def make(cells):
    import torch, pathlib; from bank import Bank, percent
    for kind in ("gap", "moved"):
        I, L, N = [], [], []
        for c in sorted(c for c in cells if pathlib.Path(c).name.startswith(kind)):
            q = int(pathlib.Path(c).stem.split("_")[1]); v, p, k, on, r = Bank([dict(np.load(c))], "cuda" if torch.cuda.is_available() else "cpu", seed=9000 + q + 500 * (kind == "moved"))(10); v = percent(v)[:, 0].cpu().numpy()
            for j in range(10): o = on[j]; l = np.zeros((400, 5)); m = torch.stack([p[j, :, 0], p[j, :, 1], k[j], 0 * k[j], r["layer"][j]], 1)[o].cpu().numpy(); l[:len(m)] = m; I.append(v[j]); L.append(l); N.append((q, int(r["thick"][j]), float(r["blur"][j]), float(r["jitter"][j]), float(r["dose"][j]), float(r["clean"][j])))
        if I: np.savez_compressed(OUT / f"new_{kind}.npz", I=np.array(I, np.float32), L=np.array(L), info=np.array(N)); print(kind, len(I), "images")


def one_push(a):
    import planted; i, push = a; I, p, far, d = planted.draw(i, push, 1000 * i + int(push)); L = labels(i).copy(); L[:, :2] = p; l = np.zeros((400, 5)); l[:len(L)] = L; f = np.zeros((4, 3)); f[:len(far)] = np.column_stack([far, d]); return I, l, f, (i, push)


def pushed(W):
    S = [i for i in split()[0] if meta()[i]["group"] != "clean"][40:64]
    with Pool(W) as P: R = P.map(one_push, [(i, p) for i in S for p in (15., 30., 60.)], chunksize=1)
    np.savez_compressed(OUT / "new_pushed.npz", I=np.array([r[0] for r in R], np.float32), L=np.array([r[1] for r in R]), far=np.array([r[2] for r in R]), info=np.array([r[3] for r in R])); print("pushed", len(R))


def net_positions(I, f):
    import torch, learn; D = "cuda" if torch.cuda.is_available() else "cpu"; w = torch.load(f, map_location="cpu", weights_only=True)
    if "config" in w:      # the organisers' network, their prediction (average of the four flips) and their peak reading, default settings
        import example; m = example.module(); n = m.build_unet(w["config"]["base"], w["config"]["depth"]); n.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in w["state_dict"].items()}); q = np.percentile(I, [1, 99], axis=(1, 2))[:, :, None, None]; J = ((I - q[0]) / (q[1] - q[0])).astype(np.float32)
        return [[(x, y) for x, y, _ in p] for p in m.peaks_from_heatmap(m.predict(n.to(D), J, torch.device(D)), .2, 1.5 / m.PIXEL_A)]
    n = learn.UNet().to(D).eval(); n.load_state_dict(w); out = []; from scipy.ndimage import maximum_filter
    for i in I: learn._net = n; n.name = str(f); out.append(learn.locate(i, str(f))[0].tolist())
    return out


def add(s, more): f = OUT / f"pos_{s}.json"; r = json.load(open(found(s))) if found(s).exists() else {}; r.update(more); f.parent.mkdir(parents=True, exist_ok=True); json.dump(r, open(f, "w"))


def fit_one(a): import methods; h, I = a; return [list(map(float, x)) for x in methods.RUN[h](I, -1)[0]] if h else None


def score(s, pos, images=None):
    """Per image: position errors (pm) of inner columns, missed, and the four distances: measured and true."""
    from evaluate import axes; from distances import pairs; _, L = load(s); out = []
    for P, l in zip(pos, L):
        P = np.array(P, float).reshape(-1, 2); u, v = axes(l); q = np.full((len(l), 2), np.nan)
        if len(P): C = cdist(P, l[:, :2]); j, k = linear_sum_assignment(np.where(C < 50.4 / PX, C, 1e3)); o = C[j, k] < 50.4 / PX; q[k[o]] = P[j[o]]
        inner = np.minimum(l[:, :2], 255 - l[:, :2]).min(1) >= 12; z = pairs(l, u, v); z = z[inner[z[:, 0]] & inner[z[:, 1]] & ~np.isnan(q[z[:, 0], 0]) & ~np.isnan(q[z[:, 1], 0])]; m = lambda X: np.where(z[:, 2] == 3, np.abs((X[z[:, 1]] - X[z[:, 0]]) @ v), np.linalg.norm(X[z[:, 1]] - X[z[:, 0]], axis=1)) * PX
        out.append(dict(e=((q - l[:, :2]) * PX)[inner & ~np.isnan(q[:, 0])], miss=int(np.isnan(q[:, 0]).sum()), false=len(P) - int((~np.isnan(q[:, 0])).sum()), n=len(l), k=z[:, 2], got=m(q), true=m(l[:, :2]), q=q))
    return out


def table(s):
    R = json.load(open(found(s))); z = np.load(new(s)) if s in ("gap", "moved", "pushed") else None; res = {}
    for h, pos in R.items():
        Q = score(s, pos); e = np.concatenate([r["e"] for r in Q]); im = lambda k, f: np.array([f(r, r["k"] == k) for r in Q if (r["k"] == k).any()]); d = [im(k, lambda r, m: (r["got"][m] - r["true"][m]).mean()) for k in range(4)]; N = sum(r["n"] for r in Q)
        t = dict(missed=sum(r["miss"] for r in Q) / N, false=sum(r["false"] for r in Q) / N, rms=float(np.sqrt((e ** 2).mean())), **{n: (float(x.mean()), float(x.std())) for n, x in zip(("inplane", "SeIn", "InSe", "gap"), d)})
        if s == "gap":      # one point per crystal: does the measured gap follow the true one?
            c = z["info"][:, 0]; g, tr = im(3, lambda r, m: r["got"][m].mean()), im(3, lambda r, m: r["true"][m].mean()); c = c[[(r["k"] == 3).any() for r in Q]]; x, y = np.array([tr[c == q].mean() for q in np.unique(c)]), np.array([g[c == q].mean() for q in np.unique(c)]); t["slope"] = float(np.polyfit(x, y, 1)[0]); t["crystals"] = [x.round(2).tolist(), y.round(2).tolist()]; t["per crystal"] = (float((y - x).mean()), float((y - x).std()), float(np.abs(y - x).max()))
        if s == "moved": a, b = (np.concatenate([r[w][r["k"] == 3] for r in Q]) for w in ("got", "true")); t["slope"] = float(np.polyfit(b, a, 1)[0])
        if s == "pushed":
            for p in (15, 30, 60):
                sh, lost = [], 0
                for r, f, i in zip(Q, z["far"], z["info"]):
                    if i[1] != p: continue
                    L = None
                    for a, dx, dy in f: w = r["q"][int(a)]; tr = load_xy(s, r, int(a), z, i); nan = np.isnan(w[0]); lost += nan; sh += [] if nan else [1 + float(((w - tr) * PX) @ [dx, dy]) / p ** 2]
                t[f"push {p}"] = (float(np.median(sh)), int(lost))
        res[h] = t; print("%-26s missed %.2f%% false %.2f%% rms %.2f | in-plane %+.2f+-%.2f Se-In %+.2f+-%.2f In-Se %+.2f+-%.2f GAP %+.2f+-%.2f" % (h, 100 * t["missed"], 100 * t["false"], t["rms"], *t["inplane"], *t["SeIn"], *t["InSe"], *t["gap"]), " ".join(f"{k} {np.round(v, 3)}" for k, v in t.items() if k in ("slope", "per crystal") or k.startswith("push")), flush=True)
    OUT.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT / f"table_{s}.json", "w"), indent=1)


def load_xy(s, r, a, z, i): n = [tuple(q) for q in z["info"]].index(tuple(i)); return z["L"][n][a, :2]


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "make": make(a)
    elif c == "pushed": pushed(int(a[0]))
    elif c == "table": table(a[0])
    elif c == "nets":
        I, _ = load(a[0])
        for q in a[1:]: h, f = q.split("="); add(a[0], {h: [[list(map(float, x)) for x in p] for p in net_positions(I, f)]}); print(a[0], h, "done", flush=True)
    elif c == "fits":
        I, _ = load(a[0])
        with Pool(int(a[1])) as P:
            for h in a[2:]: add(a[0], {h: P.map(fit_one, [(h, i) for i in I], chunksize=1)}); print(a[0], h, "done", flush=True)

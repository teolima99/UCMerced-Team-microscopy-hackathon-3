"""Evidence about each candidate segmentation of an image, without its ground truth. python features.py WORKERS -> outputs/1.8/features.npz
Groups: agree_* (the other candidates), edge_* (do the borders lie on image edges), shape_* (fragments, holes, roughness),
inside_* (is each region made of one kind of grey level). File metadata and compression are never read."""
import collections, csv, sys
from multiprocessing import Pool
import numpy as np
import cv2
import tifffile
from scipy.ndimage import label, gaussian_filter

R = "../../data/1.8/x/"; CL = (1, 2, 3, 4)
L = collections.defaultdict(dict)
for r in csv.DictReader(open("../../data/1.8/labels.csv")): L[r["image_id"]][r["slot"]] = (r["image"], r["label"])
KEY = {r["image_id"]: r for r in csv.DictReader(open("../../data/1.8/key.csv"))}


def iou(a, b):
    o = []
    for c in CL:
        x, y = a == c, b == c; u = (x | y).sum()
        if u > 50: o.append((x & y).sum() / u)
    return float(np.mean(o)) if o else 1.


def border(m):
    b = np.zeros(m.shape, bool); d = m[:, 1:] != m[:, :-1]; b[:, 1:] |= d; b[:, :-1] |= d; d = m[1:] != m[:-1]; b[1:] |= d; b[:-1] |= d; return b


def one(i):
    S = sorted(L[i]); x = tifffile.imread(R + L[i][S[0]][0]).astype(np.float32); M = {s: tifffile.imread(R + L[i][s][1]) for s in S}
    g = gaussian_filter(x, 2.5); gy, gx = np.gradient(g); e = np.hypot(gx, gy); e /= np.percentile(e, 90) + 1e-6; emax = cv2.dilate(e, np.ones((13, 13)))
    sm = gaussian_filter(x, 1.5); one_hot = np.stack([sum((M[s] == c).astype(np.int8) for s in S) for c in (0,) + CL]); out = []
    truth = [s for s in S if KEY[i][s] == "proofread"][0]
    sure = one_hot.max(0) == len(S); ref = {c: (np.median(sm[sure & (one_hot[k] == len(S))]) if (sure & (one_hot[k] == len(S))).sum() > 200 else np.nan) for k, c in enumerate((0,) + CL)}
    sd = {c: (sm[sure & (one_hot[k] == len(S))].std() if (sure & (one_hot[k] == len(S))).sum() > 200 else np.nan) for k, c in enumerate((0,) + CL)}
    for s in S:
        m = M[s]; f = {}; others = [M[t] for t in S if t != s]
        v = np.stack([sum((o == c).astype(np.int8) for o in others) for c in (0,) + CL]); maj = v.argmax(0); a = [iou(m, o) for o in others]
        f["agree_mean"], f["agree_min"], f["agree_max"], f["agree_majority"] = np.mean(a), np.min(a), np.max(a), iou(m, maj)
        alone = (v.max(0) == len(others)) & (m != maj); f["agree_alone"] = np.log1p(alone.sum())
        lb, n = label(alone); sz = np.bincount(lb.ravel())[1:] if n else np.zeros(1); f["agree_alone_largest"] = np.log1p(sz.max())
        b = border(m); bx = b & ~border(maj); f["edge_mean"] = e[b].mean(); f["edge_ratio"] = (e[b] / (emax[b] + .05)).mean(); f["edge_weak"] = (e[b] < .5).mean()
        f["edge_own"] = np.log((e[bx].mean() if bx.sum() > 20 else e[b].mean()) + .05) - np.log(e[b].mean() + .05)
        fr = hol = per = 0
        for c in CL:
            z = m == c
            if not z.any(): continue
            _, n = label(z); _, h = label(~z); fr += n; hol += h - 1; per += border(z).sum() / np.sqrt(z.sum())
        f["shape_fragments"], f["shape_holes"], f["shape_rough"] = np.log(fr + 1), np.log(hol + 1), per
        sb = gaussian_filter((b > 0).astype(np.float32), 3); f["shape_jagged"] = sb[b].mean()
        q = [abs(sm[alone & (m == c)].mean() - ref[c]) / (sd[c] + 3) - abs(sm[alone & (m == c)].mean() - ref[k]) / (sd[k] + 3) for c in (0,) + CL for k in (0,) + CL if k != c and (alone & (m == c) & (maj == k)).sum() > 100 and np.isfinite(ref[c] + ref[k])]
        f["inside_alone"] = float(np.mean(q)) if q else 0.
        dis = ~sure; f["inside_fit"] = -float(np.mean([min(abs(sm[dis & (m == c)].mean() - ref[c]) / (sd[c] + 3), 5) for c in (0,) + CL if (dis & (m == c)).sum() > 30 and np.isfinite(ref[c])] or [0]))
        out.append((f, KEY[i][s], iou(m, M[truth]), s))
    return i, L[i][S[0]][0].split("/")[2], out


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as p: Q = p.map(one, sorted(L), chunksize=2)
    n = list(Q[0][2][0][0])
    np.savez("../../outputs/1.8/features.npz", X=np.array([[[c[0][k] for k in n] for c in q[2]] for q in Q]), who=np.array([[c[1] for c in q[2]] for q in Q]), iou=np.array([[c[2] for c in q[2]] for q in Q]), batch=[q[1] for q in Q], names=n, ids=[q[0] for q in Q])

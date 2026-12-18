"""Scores on the pixels that carry a phase label. Phase 1 is martensite; one pixel is 1/32 micrometre."""
import numpy as np
from scipy import ndimage as ndi

SMALL = 1024  # pixels: islands below 1 square micrometre
TOL = 2       # pixels: tolerance of a boundary


def image_row(pred, gt):
    ok = gt != 255
    p, g = (pred == 1) & ok, (gt == 1) & ok
    row = dict(tp=int((p & g).sum()), fp=int((p & ~g).sum()), fn=int((~p & g).sum()), tn=int((~p & ~g & ok).sum()))
    row["frac_gt"], row["frac_pred"] = 100 * g.sum() / ok.sum(), 100 * p.sum() / ok.sum()
    lab, n = ndi.label(g)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    cover = np.bincount(lab.ravel(), weights=p.ravel(), minlength=n + 1)[1:] / np.maximum(size, 1)
    small = (size >= 30) & (size < SMALL)
    row["small_n"], row["small_found"] = int(small.sum()), int((cover[small] >= 0.5).sum())
    edge = lambda m: m & ndi.binary_dilation(~m & ok)
    ep, eg = edge(p), edge(g)
    near = lambda a, b: (a & (ndi.distance_transform_edt(~b) <= TOL)).sum()
    row["edge_p"], row["edge_g"] = int(ep.sum()), int(eg.sum())
    row["edge_p_ok"], row["edge_g_ok"] = int(near(ep, eg)), int(near(eg, ep))
    return row


def summary(rows):
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    e = np.array([r["frac_pred"] - r["frac_gt"] for r in rows])
    m, f = s["tp"] / (s["tp"] + s["fp"] + s["fn"]), s["tn"] / (s["tn"] + s["fp"] + s["fn"])
    bp, br = s["edge_p_ok"] / max(s["edge_p"], 1), s["edge_g_ok"] / max(s["edge_g"], 1)
    return dict(mIoU=(m + f) / 2, IoU_martensite=m, IoU_ferrite=f,
                precision_martensite=s["tp"] / (s["tp"] + s["fp"]), recall_martensite=s["tp"] / (s["tp"] + s["fn"]),
                precision_ferrite=s["tn"] / (s["tn"] + s["fn"]), recall_ferrite=s["tn"] / (s["tn"] + s["fp"]),
                fraction_error=e.mean(), fraction_abs_error=np.abs(e).mean(),
                small_islands_found=s["small_found"] / max(s["small_n"], 1), boundary_F1=2 * bp * br / max(bp + br, 1e-9))

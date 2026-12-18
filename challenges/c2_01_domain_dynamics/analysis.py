"""What the whole HH record says about the mechanism (a description, not a forecast).

Usage: python analysis.py decoded.npz results_folder
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ni

import forecast as F
import walls as W

NM = 1e3 * W.PX


def moved(m, a, b):
    """For each wall pixel of frame a: distance in nm to the nearest pixel still unswitched in frame b."""
    edge = m[a] & ~ni.binary_erosion(m[a], border_value=1)
    return edge, ni.distance_transform_edt(~m[b]) * NM


def direction(h, area):
    """Direction of the stripes in topography (degrees from x), from the structure tensor, and its strength 0-1."""
    g = ni.gaussian_filter(h, 1) - ni.gaussian_filter(h, 6)
    gy, gx = np.gradient(g)
    area = ni.binary_erosion(area, iterations=8)
    q = ((gx + 1j * gy)[area] ** 2)
    return (np.rad2deg(np.angle(q.sum())) / 2 + 90) % 180, float(abs(q.sum()) / np.abs(q).sum())


D = W.load(sys.argv[1]); out = Path(sys.argv[2]); m, v = D["m"], D["v"]
R = W.regions(m[0].shape); res = {}
n = np.arange(1, len(v)); V = v[1:]; r = F.retreat(m)
res["retreat_nm"] = r.tolist()

print("1. same bias, later visit: mean retreat nm/frame")
for b in (8.5, 9.0, 9.5, 10.0):
    print(f"   {b} V:", {int(i): round(float(x), 1) for i, x in zip(n, r) if V[i - 1] == b})

print("2. laws fitted on all 38 steps")
rng = np.random.default_rng(0); res["laws"] = {}
blocks = np.arange(len(n)) // 4
for name, (f, p0) in F.LAWS.items():
    p = F.fit_law(name, r, V, n)
    rss = ((f(p, V, n) - r) ** 2).sum(); k = len(p0)
    bic = len(n) * np.log(rss / len(n)) + k * np.log(len(n))
    bs = []
    for _ in range(400):
        i = np.concatenate([np.flatnonzero(blocks == b) for b in rng.integers(0, blocks.max() + 1, blocks.max() + 1)])
        bs.append(F.fit_law(name, r[i], V[i], n[i]))
    ci = np.percentile(bs, [2.5, 97.5], 0)
    res["laws"][name] = dict(p=p.tolist(), ci=ci.T.tolist(), rms=float(np.sqrt(rss / len(n))), bic=float(bic))
    print(f"   {name:15s} rms {np.sqrt(rss / len(n)):.2f} nm  BIC {bic:.1f}  p {np.round(p, 2)}  95 % {np.round(ci.T, 2).tolist()}")

print("3. step up against step down of the bias (frames 10-35, where both happen)")
sel = (n >= 10) & (n <= 35); up = np.diff(v) > 0
for nm, g in {"all": np.ones_like(m[0]), **R}.items():
    q = F.retreat(m, g); print(f"   {nm:14s} up {q[sel & up].mean():.1f}  down {q[sel & ~up].mean():.1f} nm/frame")
    obs = q[sel & up].mean() - q[sel & ~up].mean()
    # permutation test of the labels after removing the trend with frame number
    t = np.polyfit(n[sel], q[sel], 1); e = q[sel] - np.polyval(t, n[sel]); u = up[sel]
    d0 = e[u].mean() - e[~u].mean(); pm = [(lambda w: e[w].mean() - e[~w].mean())(rng.permutation(u)) for _ in range(5000)]
    res.setdefault("updown", {})[nm] = [float(q[sel & up].mean()), float(q[sel & ~up].mean()), float(np.mean(np.array(pm) >= d0))]
    print(f"      detrended difference {d0:.1f} nm, chance p = {res['updown'][nm][2]:.3f}")

print("4. pinning: walls on a grain boundary against walls inside the central grain, frames 10 -> 38")
edge, dist = moved(m, 10, 38)
gb = np.zeros_like(m[0])
for g in R.values():
    gb |= g & ~ni.binary_erosion(g, border_value=1)
from matplotlib.path import Path as P
yy, xx = np.mgrid[:242, :242]
arc = np.array([(5.6, 6.95), (6.6, 6.75), (7.4, 6.3), (8.2, 5.6), (9.0, 4.8), (9.7, 4.15)]) / W.PX - 3   # upper rim of the grain, from topography
line = np.concatenate([np.linspace(a, b, 60) for a, b in zip(arc[:-1], arc[1:])])
near = np.zeros_like(gb); near[line[:, 1].round().astype(int), line[:, 0].round().astype(int)] = True
near = ni.distance_transform_edt(~near) < 7
c = R["central grain"] | near
for nm, w in (("on the rim", edge & near), ("inside", edge & c & ~near)):
    res.setdefault("pinning", {})[nm] = [int(w.sum()), float(np.median(dist[w])), float((dist[w] < 2 * NM).mean())]
    print(f"   {nm}: {w.sum()} wall pixels, median retreat {np.median(dist[w]):.0f} nm, still within 2 pixels {100 * (dist[w] < 2 * NM).mean():.0f} %")

print("5. direction of motion against the stripes (frames 10 -> 38)")
res["stripes"] = {}
gy, gx = np.gradient(ni.gaussian_filter(m[10].astype(float), 1.5)); nrm = np.angle(gx + 1j * gy)
for nm, fr in (("striped grain", 10), ("central grain", 0)):
    ang, coh = direction(D["h"][fr], R[nm])
    rel = np.abs(np.cos(nrm - np.deg2rad(ang)))                  # 1 = wall moves along the stripes, 0 = across them
    e = edge & R[nm] & ~near
    al, ac = dist[e & (rel > .8)], dist[e & (rel < .4)]
    res["stripes"][nm] = dict(angle=float(ang), coherence=coh, along=[len(al), float(al.mean())], across=[len(ac), float(ac.mean())])
    print(f"   {nm}: stripes at {ang:.0f} deg (coherence {coh:.2f}); mean retreat along {al.mean():.0f} nm ({len(al)} px), across {ac.mean():.0f} nm ({len(ac)} px)")
print("6. odd against even frames, last 8 steps:", np.round(r[-8:], 1))
res["electrostatics"] = None
late = ni.binary_erosion(m.all(0), iterations=3)
s = D["x"][:, late].mean(1); fit = np.polyfit(v[2:], s[2:], 1)
res["signal_unswitched"] = dict(slope_pm_per_V=float(fit[0]), mean=float(s.mean()))
print(f"7. signal of never-switched area: mean {s.mean():.2f} pm, slope {fit[0]:+.3f} pm/V")
json.dump(res, open(out / "analysis.json", "w"), indent=1)

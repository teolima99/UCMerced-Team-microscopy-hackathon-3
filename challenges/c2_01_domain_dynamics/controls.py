"""Attempts to break the reading of analysis.py: other boundaries, moved outlines, random curves, zero level, rendering.

Usage: python controls.py decoded.npz
"""
import sys

import matplotlib
import numpy as np
from PIL import Image
from scipy import ndimage as ni
from scipy.spatial import cKDTree

import decode
import forecast as F
import walls as W

NM = 1e3 * W.PX
RIM = [(5.6, 6.95), (6.6, 6.75), (7.4, 6.3), (8.2, 5.6), (9.0, 4.8), (9.7, 4.15)]
LINES = {"central grain, upper rim": RIM,                     # drawn by hand on the topography, um
         "striped grain, lower left side": [(0, 6.95), (2.5, 5.25)],
         "striped grain, side to the central grain": [(2.5, 5.25), (4.4, 6.15), (5.6, 6.95)],
         "central grain, left side": [(4.4, 6.15), (3.6, 5.8), (3.0, 4.3), (2.3, 0)],
         "striped grain, right end": [(5.6, 6.95), (5.2, 10)],
         "central grain, right side": [(9.7, 4.15), (9.2, 0)]}


def points(p):
    p = np.array(p) / W.PX - 3
    return np.concatenate([np.linspace(a, b, 80) for a, b in zip(p[:-1], p[1:])])


def band(q, width=7):
    z = np.zeros((242, 242), bool)
    q = q.round().astype(int)
    q = q[((q >= 0) & (q < 242)).all(1)]
    if len(q) == 0:
        return z
    z[q[:, 1], q[:, 0]] = True
    return ni.distance_transform_edt(~z) < width


def wall_and_retreat(m, a=10, b=38):
    return m[a] & ~ni.binary_erosion(m[a], border_value=1), ni.distance_transform_edt(~m[b]) * NM


def line(name, d):
    print(f"   {name:42s} {len(d):4d} wall pixels, median retreat {np.median(d):5.0f} nm, still (< 2 pixels) {100 * (d < 2 * NM).mean():3.0f} %")


D = W.load(sys.argv[1]); m, v, R = D["m"], D["v"], W.regions()
e, d = wall_and_retreat(m); rim = band(points(RIM)); rng = np.random.default_rng(0)

print("1. every grain boundary, walls closer than 7 pixels, frames 10 -> 38")
for k, p in LINES.items():
    line(k, d[e & band(points(p))])
line("inside the central grain", d[e & R["central grain"] & ~rim])
line("all walls except the rim", d[e & ~rim])

print("2. rim: share of the pixels just outside it that had switched already in frame 0")
out = band(points(RIM) + np.array([.6, .8]) * 8, 3) & ~R["central grain"]
print(f"   {100 * (~m[0][out]).mean():.0f} %")
j = [np.median(d[e & band(points(np.array(RIM) + rng.normal(0, 3 * W.PX, (6, 2))))]) for _ in range(200)]
print(f"   corners moved at random by 3 pixels, 200 times: median retreat {np.median(j):.0f} nm, largest {np.max(j):.0f}")
l = points(RIM); c = l.mean(0); o = []
while len(o) < 1000:                                         # same curve, turned and moved, with at least 60 wall pixels
    t = rng.uniform(0, 2 * np.pi)
    z = band((l - c) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + rng.uniform(0, 242, 2)) & e
    if z.sum() >= 60 and (z & rim).sum() < .1 * z.sum():
        o.append((np.median(d[z]), (z & R["central grain"]).sum() / z.sum()))
o = np.array(o); i = o[:, 1] > .8
print(f"   same curve in 1000 random places: median retreat < 2 pixels in {100 * (o[:, 0] < 2 * NM).mean():.0f} % of them; of the {i.sum()} in the central grain, {100 * (o[i, 0] < 2 * NM).mean():.0f} %")

print("3. striped grain: separate pieces of wall that face along the stripes")
gy, gx = np.gradient(ni.gaussian_filter(m[10].astype(float), 1.5))
lab, n = ni.label(e & R["striped grain"] & ~rim & (abs(np.cos(np.angle(gx + 1j * gy) - np.deg2rad(10))) > .8), np.ones((3, 3)))
for k in range(1, n + 1):
    y, x = np.nonzero(lab == k)
    print(f"   {len(y)} pixels at x {(x.mean() + 3) * W.PX:.1f}, y {(y.mean() + 3) * W.PX:.1f} um: mean retreat {d[lab == k].mean():.0f} nm")

print("4. slowing at equal bias: retreat per frame over all the walls, and over the walls that still move before frame 38")
A = m.sum((1, 2)) * W.PX ** 2; r = F.retreat(m)
for w in (2, 3, 5):
    far = ~ni.binary_dilation(m.all(0), iterations=w)
    q = 1e3 * (A[:-1] - A[1:]) / np.array([W.wall_length(x & far) for x in m[:-1]])
    for b in (8.5, 9.):
        s = v[1:] == b
        print(f"   {b} V, frames {(np.flatnonzero(s) + 1).tolist()}: all {r[s].round(1).tolist()}, moving walls only (margin {w}) {q[s].round(1).tolist()}")

print("5. signal in pm, first / middle / last frames")
for k, a in (("never switched", ni.binary_erosion(m.all(0), iterations=3)), ("switched from the start", ni.binary_erosion((~m).all(0), iterations=6))):
    s = D["x"][:, a].mean(1); print(f"   {k}: {s[:3].mean():.1f} / {s[18:21].mean():.1f} / {s[-3:].mean():.1f}")
print("   zero level moved:")
for z in (-1.5, 1.5, 3.):
    mm = np.stack([W.clean(ni.gaussian_filter(a, 1.2) < z) for a in D["x"]])
    ee, dd = wall_and_retreat(mm)
    print(f"   {z:+.1f} pm: rim {np.median(dd[ee & rim]):.0f} nm, inside {np.median(dd[ee & R['central grain'] & ~rim]):.0f} nm")

print("6. rendering: a disc of radius 50 pixels (4 um) with the noise of the data, through colours, 256-colour GIF palette and back")
late, sw = ni.binary_erosion(m.all(0), iterations=3), ni.binary_erosion((~m).all(0), iterations=6)
raw = np.load(sys.argv[1]); c3 = slice(3, 245)
amp, ph = raw["HH_amplitude"][10][c3, c3], raw["HH_phase"][10][c3, c3]
yy, xx = np.mgrid[:248, :248]; disc = np.hypot(yy - 124, xx - 124) < 50
pick = [rng.integers(0, g.sum(), disc.shape) for g in (late, sw)]
a0 = np.where(disc, amp[late][pick[0]], amp[sw][pick[1]]); p0 = np.where(disc, ph[late][pick[0]], ph[sw][pick[1]])
lo, hi = decode.AMP_LIM["HH"]
rgb = np.concatenate([matplotlib.colormaps[decode.MAPS[k]](u)[..., :3] for k, u in (("amplitude", (a0 - lo) / (hi - lo)), ("phase", (p0 + 90) / 360))], 1)
im = Image.fromarray((rgb * 255).round().astype(np.uint8)).quantize(256).convert("RGB")
back = [cKDTree(matplotlib.colormaps[decode.MAPS[k]](np.linspace(0, 1, 510))[:, :3] * 255).query(p.reshape(-1, 3).astype(float))[1].reshape(248, 248) / 509
        for k, p in (("amplitude", np.asarray(im)[:, :248]), ("phase", np.asarray(im)[:, 248:]))]
for nm, a, p in (("before", a0, p0), ("after", lo + back[0] * (hi - lo), -90 + 360 * back[1])):
    s = W.signed_signal(a[None], p[None])[0]; s = s if s[124:].mean() > s[disc].mean() else -s
    q = W.clean(ni.gaussian_filter(s, 1.2) < 0)
    print(f"   {nm}: equivalent radius {np.sqrt(q.sum() / np.pi):.2f} pixels, {((q != disc).sum())} pixels wrong")

print("7. series not used: correlation over the frames between tip bias and the signal averaged over the whole image")
for s in ("CC", "DD", "HH"):
    z = raw[f"{s}_amplitude"] * np.exp(1j * np.deg2rad(raw[f"{s}_phase"]))
    x = np.real(z * np.exp(-.5j * np.angle((z ** 2).sum()))); x = x if np.median(x) > 0 else -x
    b = raw[f"{s}_bias"]; pos = (x > 0).mean((1, 2))
    print(f"   {s}: bias {b.min():.1f} to {b.max():.1f} V, correlation {np.corrcoef(b, x.mean((1, 2)))[0, 1]:+.2f}, share of the image with positive sign {100 * pos.min():.0f} to {100 * pos.max():.0f} %")

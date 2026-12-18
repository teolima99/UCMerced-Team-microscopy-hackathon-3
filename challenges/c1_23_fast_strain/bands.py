"""Are the faint horizontal bands of the strain map made by the scan? python bands.py      (seconds; reads the fields of the real pairs saved by evaluate.py)
A slip or a drift between two scan lines moves a whole row: its strain is the same from the left to the right of the image. A vertical derivative also draws short flat bands from
plain noise, so the horizontal strain, whose noise must then lie in vertical bands, is the control: there the same test is made along columns.
Only the upper part of each pair is used (y < 1000 px), above the crack and 14 grid points away from the borders; both strains lose their slow change across the field first."""
import os
import numpy as np
from scipy.ndimage import gaussian_filter

CACHE = os.environ.get('C123_OUT', 'out') + '/cache'

lag = lambda a: next((l for l in range(1, len(a) // 2) if np.mean(a[l:] * a[:-l]) < .5 * np.mean(a * a)), len(a) // 2) * 8     # distance, px, at which the pattern has half forgotten itself
for key, top in (("2500x", 1000), ("1000x", 1000)):
    z = np.load(f"{CACHE}/fields_{key}.npz"); ys = z["ys"]
    for m in ("dic", "net"):
        for c, name in ((1, "vertical strain, rows"), (0, "horizontal strain, columns")):
            s = z["strain_" + m][14:-14, 14:-14, c][ys[14:-14] < top] * 100; s = s - gaussian_filter(s, 20)
            if c == 0: s = s.T
            h = s.shape[1] // 2; share = s.mean(1).var() / s.var(); r = np.corrcoef(s[:, :h].mean(1), s[:, h:].mean(1))[0, 1]
            print(f"{key} {m:4s}{name:28s} spread {s.std():.3f} %   bands: {lag(s.T):3d} px long, {lag(s):3d} px thick   share of the variance that is the same along the whole line {share:.0%}   left half against right half: correlation {r:+.2f}")

# 1000x: how exactly do the stripes follow the edges of the image? Shift that matches the profile of the first quarter of their length to that of the last quarter
z = np.load(f"{CACHE}/fields_1000x.npz"); ys = z["ys"]; D = np.arange(-4, 4.01, .05)
for c, name in ((1, "along rows"), (0, "along columns")):
    s = z["strain_dic"][14:-14, 14:-14, c][ys[14:-14] < 1000] * 100; s = s - gaussian_filter(s, 20); s = s.T if c == 0 else s
    q = s.shape[1] // 4; a, b = s[:, :q].mean(1), s[:, -q:].mean(1); g = np.arange(len(a)); u = np.arange(4, len(a) - 4, .05)
    r = [np.corrcoef(np.interp(u, g, a), np.interp(u + d, g, b))[0, 1] for d in D]; k = int(np.argmax(r)); long = .75 * s.shape[1] * 8
    print(f"1000x, stripes {name}: shifted by {D[k] * 8:+.1f} px over {long:.0f} px = {np.degrees(D[k] * 8 / long):+.2f} degrees (correlation {r[k]:.2f})")
z = np.load(f"{CACHE}/fields_2500x.npz"); ys, xs = z["ys"], z["xs"]; print("\n2500x, vertical strain in %, mean over 48 px of height and a quarter of the width (left to right)")
for y in range(880, 1264, 48): print(f"  y {y}-{y + 48}:", *(f"{m}" + "".join(f"{np.nanmean(q) * 100:7.2f}" for q in np.array_split(z["strain_" + m][(ys >= y) & (ys < y + 48), 6:-6, 1], 4, 1)) + "  " for m in ("dic", "net")))

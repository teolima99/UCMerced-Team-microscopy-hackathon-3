"""How repeatable is the reference itself? Nital and Vilella images show the same place after two etchings, each with its own mask.
Align the two full-size carbide masks (shift only) and compare the carbide fraction in the common area.   python repeat.py RAW SELECTION.csv"""
import sys
import numpy as np, pandas as pd
from PIL import Image
from scipy.fft import fft2, ifft2

raw, sel = sys.argv[1:3]; t = pd.read_csv(sel); t = t[t["view"] == "bse_low"]
load = lambda i: (np.asarray(Image.open(f"{raw}/Masks/{i}_Mask.png").convert("RGB")) == [255, 0, 255]).all(-1)
for (s, k), g in t.groupby(["specimen", t.roi.str.extract("_(Overview|Detail)_", expand=False)]):
    a, b = (load(g[g.roi.str.endswith(e)].file_id.iloc[0]) for e in ("Nital", "Vilella"))
    n = [int(x) for x in np.array(a.shape) + b.shape]; A, B = a - a.mean(), b - b.mean()
    c = ifft2(fft2(A, n) * np.conj(fft2(B, n))).real; dy, dx = (int(v - m if v > m // 2 else v) for v, m in zip(np.unravel_index(c.argmax(), c.shape), n))
    y0, x0 = max(dy, 0), max(dx, 0); y1, x1 = min(a.shape[0], b.shape[0] + dy), min(a.shape[1], b.shape[1] + dx)
    p, q = a[y0:y1, x0:x1], b[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    print(f"{s:11s} {k:9s} shift {dy:5d} {dx:5d}  common {p.size / a.size:.2f}  Nital {100 * p.mean():.1f} %  Vilella {100 * q.mean():.1f} %  difference {100 * (q.mean() - p.mean()):+.1f}  IoU {(p & q).sum() / (p | q).sum():.2f}")

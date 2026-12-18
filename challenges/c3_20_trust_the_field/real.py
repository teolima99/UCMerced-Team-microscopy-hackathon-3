"""Real vacuum holograms (HoloDenoiser, CC BY 4.0): with nothing in the beam the corrected phase must be flat, so the true
difference between two rectangles is zero. Does the predicted error bar describe what is measured? One object and one reference
per exposure: no repeats. python real.py [DATA_FOLDER] -> results/real_vacuum.csv"""
import csv, json, pathlib, sys
import numpy as np
from PIL import Image
from trust import TOL, Z, Geometry

DATA = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2] / "data/3.20/vacuum/data/public")
CARRIER, RADIUS = (-73, 14), 32          # 32 bins of 512 pixels = the resolution of the synthetic test (8 bins of 128)
geo = Geometry((512, 512), CARRIER, RADIUS)
y, x = np.indices((512, 512))
EDGE = 32
boxes = []                               # same rectangles as in the kit (43 x 32 pixels, centres 64 pixels apart), tiled without overlap
for r in range(EDGE, 512 - EDGE - 43 + 1, 45):
    for c in range(EDGE, 512 - EDGE - 96 + 1, 128):
        for s in (0, 32):
            if c + s + 96 <= 512 - EDGE:
                g = np.zeros((512, 512)); g[r:r + 43, c + s + 64:c + s + 96] = 1; g[r:r + 43, c + s:c + s + 32] = -1
                boxes.append(g / g.clip(0).sum())
B = np.array(boxes)
inner = np.zeros((512, 512), bool); inner[EDGE:-EDGE, EDGE:-EDGE] = True
P = np.c_[np.ones(inner.sum()), x[inner], y[inner]]


def pair(o, r):
    o, r = o / o.mean(), r / r.mean()                                   # detector units cancel
    Do, Dr = geo.spectrum(o), geo.spectrum(r)
    M = geo.inside
    s = np.vdot(Dr[M], Do[M]) / np.vdot(Dr[M], Dr[M])
    S = np.mean(np.abs(Do - s * Dr)[geo.ring] ** 2) / (1 + abs(s) ** 2) / 512 ** 2     # what is common to both cancels, the noise stays
    Wo, Wr = np.fft.ifft2(geo.A * Do), np.fft.ifft2(geo.A * Dr)
    q = Wo * np.conj(Wr); q = q * np.exp(-1j * np.angle(q[inner].sum()))
    phase = np.angle(q)
    m = np.tensordot(B, phase, axes=2)
    sig = np.sqrt([sum(0.5 * S * 512 ** 2 * np.sum(np.abs(geo.A * np.fft.ifft2(g / W)) ** 2) for W in (Wo, Wr)) for g in B])
    coef = np.linalg.lstsq(P, phase[inner], rcond=None)[0]
    flat = phase - (coef[0] + coef[1] * x + coef[2] * y)
    m2 = np.tensordot(B, flat, axes=2)
    vis = 2 * np.abs(Wr)[inner].mean()
    return m, m2, sig, vis, S, coef[1] * 64, phase


if __name__ == "__main__":
    man, rows = json.loads((DATA / "manifest.json").read_text()), []
    for p in man["pairs"]:
        o, r = (np.asarray(Image.open(DATA / p[k]), float) for k in ("object", "reference"))
        m, m2, sig, vis, S, slope, _ = pair(o, r)
        text = np.sqrt(2 * 2 * 2 / (vis ** 2 * r.mean() * 43 * 32))       # textbook sqrt(2/(V^2 N)), recorded units taken as electrons
        rows.append(dict(group=p["group"], exposure=p["exposure_label"], units_per_pixel=r.mean(), visibility=vis, effective_electrons=1 / S, boxes=len(m),
                         predicted_sigma=np.sqrt(np.mean(sig ** 2)), measured_rms=np.sqrt(np.mean(m ** 2)), rms_without_plane=np.sqrt(np.mean(m2 ** 2)),
                         slope_rad_per_64px=slope, textbook_sigma=text, covers95=np.mean(np.abs(m) <= Z * sig), covers95_without_plane=np.mean(np.abs(m2) <= Z * sig)))
    out = pathlib.Path(__file__).parent / "results/real_vacuum.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows([{k: (f"{v:.5g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])
    print(out.read_text())

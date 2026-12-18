"""How small a grain could the real height images show? Coherence between neighbouring scan lines against wavelength along
the line: near 1 = the two lines see the same surface, near 0 = noise, or structure finer than the line distance."""
import numpy as np

from data import FILMS, NM, load_all

d = load_all()
for f in FILMS:
    num = den = 0
    for p in (1, 2, 3):
        z = d[f, p]["height"] * np.hanning(256)[None]
        F = np.fft.rfft(z, axis=1)
        a, b = F[:-1], F[1:]
        num, den = num + (a * b.conj()).real.sum(0), den + np.sqrt((abs(a) ** 2).sum(0) * (abs(b) ** 2).sum(0))
    k = np.fft.rfftfreq(256, NM)
    print(f, "coherence at wavelength", {w: round(float((num / den)[np.abs(k - 1 / w) < 0.004].mean()), 2) for w in (60, 40, 30, 20, 15, 12, 10, 8, 6, 5)})
for ch in ("height", "amplitude", "phase"):                  # what differs from one line to the next: is there a periodic pickup?
    P = sum((np.abs(np.diff(np.fft.rfft(d[f, p][ch] * np.hanning(256)[None], axis=1), axis=0)) ** 2).mean(0) for f in FILMS for p in (1, 2, 3))
    ratio = P / np.array([np.median(P[max(1, j - 6):j + 7]) for j in range(len(P))])
    j = 10 + int(np.argmax(ratio[10:]))
    print(f"{ch}: strongest periodic difference between lines at {j} cycles per line ({500 / j:.1f} nm), {ratio[j]:.1f} times its neighbours")
print("depth of the dip a parabolic tip can show between two sharp peaks, d^2 / 8R (nm), tip radius 5 / 10 / 20 / 30 nm")
for s in (7, 10, 15, 20, 30):
    print(f"  grains {s} nm apart:", [round(s * s / 8 / R, 2) for R in (5, 10, 20, 30)])

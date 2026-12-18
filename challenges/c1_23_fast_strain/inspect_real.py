"""Facts about the real pairs: noise, and where the 2500x field lies inside the 1000x image."""
import cv2, numpy as np
from data import load, REAL
for k, names in REAL.items():
    for n in names:
        a = load(n)
        L = cv2.filter2D(a, -1, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32))
        print(k, n, a.shape, 'noise sd about %.1f, contrast sd %.1f' % (1.4826 * np.median(abs(L)) / 6, cv2.GaussianBlur(a, (0, 0), 1.5).std()))
big, small = load(REAL['1000x'][0]), load(REAL['2500x'][0])
for s in np.arange(0.5, 0.75, 0.01):
    t = cv2.resize(small, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    _, m, _, p = cv2.minMaxLoc(cv2.matchTemplate(big, t, cv2.TM_CCOEFF_NORMED))
    if m > 0.4: print('scale %.2f corr %.2f field x %d-%d y %d-%d' % (s, m, p[0], p[0] + t.shape[1], p[1], p[1] + t.shape[0]))

"""Do the results survive other smoothing of the images and no drift correction? Usage: python robustness.py decoded.npz"""
import sys

import numpy as np
from scipy import ndimage as ni

import forecast as F
import test as T
import walls as W

NM = 1e3 * W.PX


def rim():
    arc = np.array([(5.6, 6.95), (6.6, 6.75), (7.4, 6.3), (8.2, 5.6), (9.0, 4.8), (9.7, 4.15)]) / W.PX - 3
    line = np.concatenate([np.linspace(a, b, 60) for a, b in zip(arc[:-1], arc[1:])])
    z = np.zeros((242, 242), bool)
    z[line[:, 1].round().astype(int), line[:, 0].round().astype(int)] = True
    return ni.distance_transform_edt(~z) < 7


near = rim()
for sigma in (.8, 1.2, 2.):
    for reg in (True, False):
        D = W.load(sys.argv[1], sigma, reg)
        m, R = D["m"], W.regions()
        d = ni.distance_transform_edt(~m[38]) * NM
        print(f"smoothing {sigma} px, drift correction {reg}")
        for a in (5, 10, 15):
            e = m[a] & ~ni.binary_erosion(m[a], border_value=1)
            gy, gx = np.gradient(ni.gaussian_filter(m[a].astype(float), 1.5))
            rel = abs(np.cos(np.angle(gx + 1j * gy) - np.deg2rad(10)))
            g = e & R["striped grain"] & ~near
            print(f"   frames {a}-38, retreat nm: rim {np.median(d[e & near]):.0f}, inside {np.median(d[e & R['central grain'] & ~near]):.0f}"
                  f" | along stripes {d[g & (rel > .8)].mean():.0f}, across {d[g & (rel < .4)].mean():.0f}")
        q = T.run(D, 21, 38)
        print("   forecast, wrong um2:", {k: round(F.score(p, m[22:])["wrong"], 2) for k, p in q.items()})

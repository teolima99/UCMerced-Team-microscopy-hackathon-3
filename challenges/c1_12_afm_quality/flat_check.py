"""Is the flat tip of degrade.py too strong a fault? There the rounding of the apex is moved out to the rim of the flat end. Here the end of the tip is cut off
instead: a parabola of radius R (assumed, not known) loses its last part. The surface is first recovered from the scan with the whole tip, then seen by the
cut one. Change of sharpness on 8 scans, against the same recovered surface seen by the whole tip. Run after degrade.py, from the repository root."""
import json
from multiprocessing import Pool
import numpy as np
import degrade as D

DEEP = 1.2      # nm, deeper parts of the tip never touch this texture


def seen(z, tip, sign=1):
    """Dilation (sign 1) or erosion (sign -1) by a tip given as heights on the fine grid."""
    n = len(tip) // 2; out = np.full(z.shape, -np.inf)
    for i, j in np.argwhere(np.isfinite(tip)): np.maximum(out, np.roll(sign * z, (i - n, j - n), (0, 1)) - tip[i, j], out=out)
    return sign * out


def cut_tip(R, a):
    n = int(np.sqrt(2 * R * DEEP + a * a) * 1.5) + 1; x = np.arange(-n, n + 1) * D.PX / 3
    h = np.clip(x[:, None] ** 2 + x[None] ** 2 - a * a, 0, None) / 2 / R
    return np.where(h < DEEP, h, np.inf)


def one_scan(i):
    D.rng = np.random.default_rng(i); z, amp, half = D.parts(i); z = D.finer(z); noise = [D.field(amp) for _ in range(2)]
    sharp = lambda s: D.measure(D.move(s[::3, ::3], 0, half) + noise[0], D.move(s[::3, ::3], 0, -half) + noise[1])['sharp']
    out = []
    for R in (5, 10, 20):
        s = seen(z, cut_tip(R, 0), -1); whole = sharp(seen(s, cut_tip(R, 0)))
        out.append([sharp(seen(s, cut_tip(R, a))) - whole for a in (2, 5, 10)])
    return out


if __name__ == '__main__':
    spread = json.load(open('outputs/1.12/degraded.json'))['spread']['sharp']
    with Pool(4) as pool: r = np.array(pool.map(one_scan, range(0, 40, 5), chunksize=1)) / spread
    print('change of sharpness / scan-to-scan spread, mean of 8 scans (smallest to largest fall); alarm limit of degrade.py: %.1f' % (-0.4282 / spread))
    for k, R in enumerate((5, 10, 20)):
        print('whole tip %2d nm, cut to a flat end of radius' % R, '   '.join('%d nm: %.1f (%.1f to %.1f)' % (a, r[:, k, j].mean(), r[:, k, j].max(), r[:, k, j].min()) for j, a in enumerate((2, 5, 10))))

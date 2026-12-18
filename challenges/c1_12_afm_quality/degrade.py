"""Controlled degradation. Surface: the real silicon texture (noise-filtered mean of both directions), changed by a physical model of each fault,
plus two independent noise fields with the measured noise spectrum. Every measure is compared with its own scan-to-scan spread."""
import csv, json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import maximum_filter1d
from data import load
from core import PX, level, move, find_shift, measure, simple
FIRST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'first_version')
sys.path.insert(0, FIRST)
from afm_quality import quality

d = load()
rng = np.random.default_rng(0)
METRICS = ['noise_nm', 'sharp', 'lag_nm', 'detail_nm', 'fb_corr', 'rms_nm', 'floor', 'old_score', 'old_score_levelled']


def finer(z, k=3):
    """Same surface on a grid k times finer (Fourier interpolation): a tip touches between the pixels too."""
    n, m = z.shape
    F = np.fft.fftshift(np.fft.fft2(z)); G = np.zeros((k * n, k * m), complex)
    y, x = (k * n) // 2 - n // 2, (k * m) // 2 - m // 2
    G[y:y + n, x:x + m] = F
    return np.fft.ifft2(np.fft.ifftshift(G)).real * k * k


def blunt(z, radius, k=3):
    """Dilation by a parabolic tip. Two parabolas add: a surface seen by a tip R, dilated with `radius`, is what a tip R + radius would see."""
    if radius == 0: return z
    z = finer(z, k); step = PX / k
    for axis in (0, 1):                      # a parabola is the sum of one parabola per axis: two passes are exact
        out = z.copy()
        for h in range(1, int(np.sqrt(2 * radius * 2.0) / step) + 1):
            drop = (h * step) ** 2 / (2 * radius)
            np.maximum(out, np.roll(z, h, axis) - drop, out=out); np.maximum(out, np.roll(z, -h, axis) - drop, out=out)
        z = out
    return z[::k, ::k]


def flat(z, radius, k=3):
    """Dilation by a flat disc. A tip with an apex T, dilated with the disc, keeps the rounding of T at the rim of a flat end of this radius."""
    if radius == 0: return z
    z = finer(z, k); n = int(radius / (PX / k) + 1e-9)
    rows = (np.roll(maximum_filter1d(z, 2 * int(np.sqrt(n * n - h * h)) + 1, axis=1, mode='wrap'), h, 0) for h in range(-n, n + 1))
    return np.maximum.reduce(list(rows))[::k, ::k]


def double(z, drop, off=(6, 9)):
    """A second apex, `drop` nm shorter, 12 and 18 nm away."""
    return z if drop is None else np.maximum(z, np.roll(z, off, (0, 1)) - drop)


def delay(z, tau, sign):
    """Feedback delay: first-order response along the fast axis, tau in nm of travel."""
    q = np.fft.fftfreq(z.shape[1], PX)
    return np.fft.ifft(np.fft.fft(z, axis=1) / (1 + sign * 2j * np.pi * q * tau), axis=1).real


def parts(i):
    """Surface estimate and noise spectrum of scan i."""
    f, b = level(d['zf'][i]), level(d['zb'][i])
    dy, dx = find_shift(f, b, 12)
    f, b = move(f, -dy / 2, -dx / 2), move(b, dy / 2, dx / 2)
    F, B = np.fft.fft2(f), np.fft.fft2(b)
    k = np.ones((9, 9)) / 81
    sm = lambda p: np.fft.ifft2(np.fft.fft2(p) * np.fft.fft2(np.pad(k, ((0, 491), (0, 491))))).real
    sm2 = lambda p: np.roll(sm(p), (-4, -4), (0, 1))
    shared, total = sm2((F * np.conj(B)).real), sm2((abs(F) ** 2 + abs(B) ** 2) / 2)
    noise = np.clip(total - shared, 0, None)
    s = np.clip(shared, 0, None)
    # square-root filter: keeps the measured power of the surface (a Wiener filter would already blunt it)
    g = np.sqrt(s / (s + noise / 2 + 1e-12))
    return np.fft.ifft2((F + B) / 2 * g).real, np.sqrt(noise), dx / 2


def field(amp):
    return np.fft.ifft2(np.fft.fft2(rng.normal(size=amp.shape)) / np.sqrt(amp.size) * amp).real


def pair(i, radius=0, noise=1, tau=0, drop=None, apex=0, background=True):
    z, amp, half = parts(i)
    z = double(flat(blunt(z, radius), apex), drop)
    f, b = delay(z, tau, 1), delay(z, tau, -1)
    f, b = move(f, 0, half) + noise * field(amp), move(b, 0, -half) + noise * field(amp)
    if background:    # the line offsets, slopes and bows of the real scan, on which the old score depends
        f, b = f + d['zf'][i] - level(d['zf'][i]), b + d['zb'][i] - level(d['zb'][i])
    return f, b


def numbers(f, b):
    o = measure(f, b); o.update(simple(f, b))
    o['old_score'] = quality(f * 1e-9, b * 1e-9)['score']; o['old_score_levelled'] = quality(level(f), level(b))['score']
    return o


CASES = [('none', {})] + [('noise', dict(noise=k)) for k in (1.1, 1.25, 1.5, 2, 3)] + [('blunt', dict(radius=r)) for r in (2, 5, 10, 20, 40, 80)] \
    + [('delay', dict(tau=t)) for t in (1, 2, 4, 8)] + [('double tip', dict(drop=h)) for h in (0.4, 0.2, 0.0)] \
    + [('flat tip', dict(apex=r)) for r in (2, 5, 10, 20)]     # last, so that the random noise of the other cases does not change


def one_scan(i):
    global rng
    rng = np.random.default_rng(i)
    out = []
    for kind, kw in CASES:
        o = numbers(*pair(i, **kw))
        out.append(dict(scan=str(d['name'][i]), kind=kind, level=float(list(kw.values())[0]) if kw else 0.0, **{m: o[m] for m in METRICS}))
    return out


if __name__ == '__main__':
    n = len(d['name'])
    session = np.array([p + (' 2' if i >= 19 else ' 1' if p == 'Bob' else '') for p, i in zip(d['probe'], d['index'])])
    real = list(csv.DictReader(open('outputs/1.12/scores.csv')))
    with Pool(4) as pool:
        rows = sum(pool.map(one_scan, range(n), chunksize=1), [])
    with open('outputs/1.12/degraded.csv', 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dev = [s in ('Albert', 'Bob 1') for s in session]; names = list(d['name'])
    base = {r['scan']: r for r in rows if r['kind'] == 'none'}
    print('check, simulated pair without fault against the real scan (mean of 40):')
    for m in METRICS: print('   %-18s real %.4f  simulated %.4f' % (m, np.mean([float(r[m]) for r in real]), np.mean([base[k][m] for k in names])))
    # spread of the real scans inside a session, where the settings do not change
    spread = {}
    for m in METRICS:
        v = np.array([float(r[m]) for r in real])
        spread[m] = np.sqrt(np.mean([v[session == s].var(ddof=1) for s in dict.fromkeys(session)]))
    print('\nmean change, in units of the scan-to-scan spread of the real scans')
    print('%-18s' % 'fault', ' '.join('%11s' % m[:11] for m in METRICS))
    table = []
    for kind, kw in CASES[1:]:
        lv = float(list(kw.values())[0])
        ch = {m: np.mean([r[m] - base[r['scan']][m] for r in rows if r['kind'] == kind and r['level'] == lv]) / spread[m] for m in METRICS}
        table.append(dict(kind=kind, level=lv, **ch)); print('%-11s %5.4g ' % (kind, lv), ' '.join('%11.1f' % ch[m] for m in METRICS))
    # alarm: reference = real scans 1-3 of the session, limits from the development sessions, then used on the others
    val = lambda m: np.array([float(r[m]) for r in real])
    order = np.arange(n) % 8
    ref = lambda m: np.array([val(m)[(session == s) & (order < 3)].mean() for s in session])
    print('\nalarm against the first three scans of the session; limit = 3 x spread of scans 4-8 in Albert and Bob 1; scans 4-8 of the other three sessions')
    al = {}
    for m, sign in (('noise_nm', 1), ('sharp', -1), ('fb_corr', -1), ('rms_nm', -1), ('floor', 1), ('old_score', -1), ('old_score_levelled', -1)):
        rel = sign * (val(m) - ref(m)); late = order >= 3; dv = np.array(dev)
        lim = 3 * np.sqrt(np.mean(rel[late & dv] ** 2))
        test = late & ~dv
        out = {'no fault (real)': float(np.mean(rel[test] > lim))}
        for kind, kw in CASES[1:]:
            lv = float(list(kw.values())[0])
            delta = np.array([next(r[m] for r in rows if r['scan'] == k and r['kind'] == kind and r['level'] == lv) - base[k][m] for k in names])
            out['%s %g' % (kind, lv)] = float(np.mean((rel + sign * delta)[test] > lim))
        al[m] = out; print('   %-18s limit %.4f ' % (m, lim), ' '.join('%s:%.0f%%' % (k, 100 * v) for k, v in out.items()))
    json.dump(dict(spread=spread, table=table, alarm=al), open('outputs/1.12/degraded.json', 'w'), indent=1)

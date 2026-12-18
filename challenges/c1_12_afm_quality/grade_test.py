"""Is the repaired 0-100 score fit to be the reward, and is our tip alarm better than a simple one? Run after real.py and degrade.py. Prints; saves outputs/1.12/grade.json.
1. Runs side by side: every number, and the width of the silicon grain along and across the scan lines (the picture's own measure of smear, used by no score).
2. Changes made to all 40 REAL scans that make the picture worse, or only look better: a slower feedback (first-order delay of both directions), smoothing, halved heights, and a
   plain shift of one direction, which is harmless. score_aligned = the same formula with exact alignment: it shows how much of the score comes from the way the two directions are aligned.
3. Tip alarm: our sharpness against the same fine / coarse power ratio from ONE forward image, with the same alarm rule (limits from Albert and Bob 1).
4. Does the alarm of sharpness depend on the two runs that set its limit? All 10 choices of two runs."""
import csv, itertools, json
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import gaussian_filter1d
import degrade as D
from core import PX, level, measure, simple, find_shift, move, COARSE, FINE, ALONG
import afm_quality                   # on the path through degrade
from afm_quality import quality

d = D.d; n = len(d['name'])
run = np.array([p + (' 2' if i >= 19 else ' 1' if p == 'Bob' else '') for p, i in zip(d['probe'], d['index'])]); RUNS = list(dict.fromkeys(run))


def one_image(f):
    """log2 of fine over coarse power along the slow axis, from one image (what sharpness is without the second direction)"""
    f = level(f); w = np.hanning(f.shape[0])[:, None] * np.hanning(f.shape[1])[None]; p = abs(np.fft.fft2((f - f.mean()) * w)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(f.shape[0], PX), np.fft.fftfreq(f.shape[1], PX), indexing='ij'); a = (abs(fx) >= ALONG[0]) & (abs(fx) < ALONG[1])
    g = lambda b: p[a & (abs(fy) >= b[0]) & (abs(fy) < b[1])].mean(); return float(np.log2(g(FINE) / g(COARSE)))


def grain(f, b):
    """full width (nm) at half height of the autocorrelation, along and across the scan lines"""
    f, b = level(f), level(b); dy, dx = find_shift(f, b, 12); z = move(f, -dy / 2, -dx / 2) + move(b, dy / 2, dx / 2); a = np.fft.ifft2(abs(np.fft.fft2(z - z.mean())) ** 2).real; a /= a[0, 0]; out = []
    for v in (a[0, :100], a[:100, 0]): i = int(np.argmax(v < .5)); out.append(2 * PX * (i - 1 + (v[i - 1] - .5) / (v[i - 1] - v[i])))
    return out


def well_aligned(f, b):
    """the same score, but the two directions are put on each other at the peak of the plain cross-correlation instead of by phase correlation"""
    own = afm_quality.phase_cross_correlation; afm_quality.phase_cross_correlation = lambda x, y, **k: (np.array(find_shift(x, y, 40)),)
    try: return quality(level(f), level(b))['score']
    finally: afm_quality.phase_cross_correlation = own


def numbers(f, b):
    m, s = measure(f, b), simple(f, b); q = quality(level(f), level(b))
    return dict(score=q['score'], score_aligned=well_aligned(f, b), sharpness=m['sharp'], noise_nm=m['noise_nm'], delay_nm=m['lag_nm'], detail_nm=m['detail_nm'], correlation=s['fb_corr'], one_image=one_image(f), **dict(zip(('along_nm', 'across_nm'), grain(f, b))))


def slow(z, tau):
    """the line followed with a first-order delay of tau nm of travel; the backward line runs the other way (tau < 0)"""
    return D.delay(level(z), abs(tau), np.sign(tau))


FAULTS = [('none', {}), ('rounder +10 nm', dict(radius=10)), ('rounder +20 nm', dict(radius=20)), ('flat 2 nm', dict(apex=2)), ('flat 5 nm', dict(apex=5)), ('noise x 1.5', dict(noise=1.5)), ('noise x 3', dict(noise=3))]


def one_scan(i):
    f, b = d['zf'][i], d['zb'][i]; g = lambda z, s: gaussian_filter1d(level(z), s, axis=1)
    out = {'as recorded': numbers(f, b)}
    for t in (1, 2, 4, 8, 16): out['feedback slower by %d nm' % t] = numbers(slow(f, t), slow(b, -t))
    out['backward image shifted by 11 nm'] = numbers(level(f), move(level(b), 0, 5.5))
    for s in (1, 2): out['smoothed along the line, sigma %d nm' % (s * PX)] = numbers(g(f, s), g(b, s))
    for s in (1, 2): out['smoothed both ways, sigma %d nm' % (s * PX)] = numbers(*(gaussian_filter1d(g(z, s), s, axis=0) for z in (f, b)))
    out['heights halved'] = numbers(f / 2, b / 2); tip = {}
    for k, kw in FAULTS: D.rng = np.random.default_rng(i); tip[k] = one_image(D.pair(i, **kw)[0])
    return out, tip


if __name__ == '__main__':
    with Pool(2) as p: r = p.map(one_scan, range(n), chunksize=1)
    R = [x[0] for x in r]; K = list(R[0]['as recorded']); real = {k: np.array([x['as recorded'][k] for x in R]) for k in K}; spread = {k: float(np.sqrt(np.mean([real[k][run == s].var(ddof=1) for s in RUNS]))) for k in K}
    J = dict(runs={s: {k: float(real[k][run == s].mean()) for k in K} for s in RUNS}, spread=spread, changed={}, tip={}, scans={str(a): {k: float(real[k][i]) for k in K} for i, a in enumerate(d['name'])})
    head = lambda t: print('\n%-38s' % t, ' '.join('%11s' % k for k in K))
    head('1. mean of each run')
    for s in RUNS: print('%-38s' % s, ' '.join('%11.3f' % J['runs'][s][k] for k in K))
    print('%-38s' % 'scan-to-scan spread', ' '.join('%11.4f' % spread[k] for k in K)); head('2. mean of the 40 scans after a change')
    for c in R[0]: J['changed'][c] = {k: float(np.mean([x[c][k] for x in R])) for k in K}; print('%-38s' % c, ' '.join('%11.3f' % J['changed'][c][k] for k in K))
    print('   scans (of 40) whose number gets better:')
    for c in list(R[0])[1:]:
        w = {k: int(sum(sg * (x[c][k] - x['as recorded'][k]) > 0 for x in R)) for k, sg in (('score', 1), ('score_aligned', 1), ('correlation', 1), ('noise_nm', -1), ('detail_nm', -1))}; J['changed'][c]['better_of_40'] = w; print('   %-38s' % c, w)
    print('\n3. tip alarm from one image; change / spread, alarms in 15 scans'); late = np.arange(n) % 8 >= 3; dv = np.isin(run, ['Albert', 'Bob 1']); v = real['one_image']
    rel = np.array([v[(run == s) & ~late].mean() for s in run]) - v; lim = 3 * np.sqrt(np.mean(rel[late & dv] ** 2)); t = late & ~dv; print('   limit %.3f, spread %.4f, false alarms %d' % (lim, spread['one_image'], sum(rel[t] > lim)))
    for k, _ in FAULTS[1:]: dl = np.array([x[1][k] - x[1]['none'] for x in r]); J['tip'][k] = [float(dl.mean() / spread['one_image']), int(sum((rel - dl)[t] > lim))]; print('   %-16s %6.1f  %2d / 15' % (k, *J['tip'][k]))
    print('\n4. sharpness, limit from two runs, tried on the 15 scans of the other three: false alarms, then alarms'); F = {(q['scan'], q['kind'], float(q['level'])): float(q['sharp']) for q in csv.DictReader(open('outputs/1.12/degraded.csv'))}
    v = real['sharpness']; rel = np.array([v[(run == s) & ~late].mean() for s in run]) - v; C = [('blunt', 10), ('blunt', 20), ('flat tip', 2), ('flat tip', 5), ('flat tip', 10)]; J['choices'] = {}
    for two in itertools.combinations(RUNS, 2):
        dv = np.isin(run, two); lim = 3 * np.sqrt(np.mean(rel[late & dv] ** 2)); t = late & ~dv; J['choices'][' + '.join(two)] = a = [int(sum(rel[t] > lim))] + [int(sum((rel - np.array([F[str(m), k, float(l)] - F[str(m), 'none', 0.0] for m in d['name']]))[t] > lim)) for k, l in C]
        print('   %-16s limit %.3f  none %d' % (' + '.join(two), lim, a[0]), ' '.join('%s %d: %d' % (*c, q) for c, q in zip(C, a[1:])))
    json.dump(J, open('outputs/1.12/grade.json', 'w'), indent=1)

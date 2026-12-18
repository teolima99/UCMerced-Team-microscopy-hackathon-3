"""Tests on the real scans only: what drives the old score, does the new measure predict a repeated scan, does it work as a reward?"""
import csv, json, os, sys
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr
from data import load
from core import level, move, find_shift, overlap, corr, undrift, measure, simple
FIRST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'first_version')
sys.path.insert(0, FIRST)
from afm_quality import quality

d = load()


def plane(z):
    y, x = np.indices(z.shape)
    X = np.c_[x.ravel(), y.ravel(), np.ones(z.size)]
    return z - (X @ np.linalg.lstsq(X, z.ravel(), rcond=None)[0]).reshape(z.shape)


n = len(d['name'])
session = np.array([p + (' 2' if i >= 19 else ' 1' if p == 'Bob' else '') for p, i in zip(d['probe'], d['index'])])
rows = []
for i in range(n):
    f, b = d['zf'][i], d['zb'][i]
    r = dict(name=str(d['name'][i]), time=str(d['time'][i]), session=str(session[i]), file_letter=str(d['file_group'][i]), place=str(d['place'][i]),
             old_score=quality(f * 1e-9, b * 1e-9)['score']   # in metres, as in the first version
             , old_score_levelled=quality(level(f), level(b))['score'])
    r.update(measure(f, b)); r.update(simple(f, b))
    z = plane((f + b) / 2)
    r['line_background_nm'] = float((z - level(z)).std())
    r['error_mV'] = float((d['ef'][i] - np.median(d['ef'][i])).std())
    rows.append(r)
with open('outputs/1.12/scores.csv', 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader()
    w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
col = lambda k: np.array([r[k] for r in rows])

first = {r['file'][:-4]: float(r['quality_score_provisional']) for r in csv.DictReader(open(os.path.join(FIRST, 'results/image_scores.csv')))}
print('0. Scores of the first version reproduced: largest difference %.4f' % max(abs(r['old_score'] - first[r['name']]) for r in rows))
print('   same formula with heights in nm: %.1f to %.1f' % (min(q := [quality(f, b)['score'] for f, b in zip(d['zf'], d['zb'])]), max(q)))
print('\n1. Old score against the background that levelling removes: Spearman %.2f (40 scans)' % spearmanr(col('old_score'), col('line_background_nm'))[0])
print('   the same inside each session:', ' '.join('%s %.2f' % (s, spearmanr(col('old_score')[session == s], col('line_background_nm')[session == s])[0]) for s in dict.fromkeys(session)))
print('   old score by order in the session (1st to 8th scan):', np.round([np.mean([r['old_score'] for j, r in enumerate(rows) if j % 8 == k]) for k in range(8)], 1))
print('   old score after line levelling: %.1f to %.1f' % (col('old_score_levelled').min(), col('old_score_levelled').max()))
for s in dict.fromkeys(session):
    m = session == s
    print('   %-7s' % s, ' '.join('%s %.3f+-%.3f' % (k, col(k)[m].mean(), col(k)[m].std(ddof=1)) for k in ('old_score', 'old_score_levelled', 'noise_nm', 'sharp', 'lag_nm', 'detail_nm', 'fb_corr', 'rms_nm', 'floor')))

lag, sens = (np.array([v[session == s].mean() for s in dict.fromkeys(session)]) for v in (col('lag_nm'), d['sens'] * 1e9))
print('   distance between directions (nm)', np.round(lag, 2), 'deflection sensitivity (nm/V)', np.round(sens), 'ratio', np.round(lag / sens * 100, 2))

print('\n2. Same place scanned twice in a row: the measured correlation against the prediction from each single scan')
mean, pred = [], []
for i in range(n):           # put the two directions on each other before averaging
    f, b = level(d['zf'][i]), level(d['zb'][i])
    dy, dx = find_shift(f, b, 12)
    mean.append((move(f, -dy / 2, -dx / 2) + move(b, dy / 2, dx / 2)) / 2)
    s2, n2 = rows[i]['surface_nm'] ** 2, rows[i]['noise_nm'] ** 2
    pred.append(s2 / (s2 + n2 / 2))


def aligned(i, j, zi=None, zj=None):
    """Scan j (or an image with the same pixels) moved and undrifted on scan i. Returns the two common parts."""
    sh = find_shift(mean[i], mean[j], 120)
    a, b = overlap(mean[i], mean[j], *sh, border=6)
    return a, undrift(a, b), sh


rep = []
for i in range(n - 1):
    j = i + 1
    if session[i] == session[j] and d['place'][i] == d['place'][j]:
        a, b, _ = aligned(i, j)
        a, b = a[10:-10, 10:-10], b[10:-10, 10:-10]
        rep.append(dict(i=i, j=j, session=str(session[i]), r=corr(a, b), predicted=float(np.sqrt(pred[i] * pred[j])),
                        old=(rows[i]['old_score'] + rows[j]['old_score']) / 2, old_levelled=(rows[i]['old_score_levelled'] + rows[j]['old_score_levelled']) / 2,
                        fb_corr=(rows[i]['fb_corr'] + rows[j]['fb_corr']) / 2, detail=-(rows[i]['detail_nm'] + rows[j]['detail_nm']) / 2,
                        noise=-(rows[i]['noise_nm'] + rows[j]['noise_nm']) / 2, sharp=(rows[i]['sharp'] + rows[j]['sharp']) / 2))
R = np.array([o['r'] for o in rep]); P = np.array([o['predicted'] for o in rep])
print('   %d pairs, measured r %.3f (%.3f to %.3f), predicted %.3f; measured/predicted %.3f to %.3f' % (len(R), R.mean(), R.min(), R.max(), P.mean(), (R / P).min(), (R / P).max()))
good = np.array([session[o['i'] - 1] == session[o['i']] if o['i'] else False for o in rep])
print('   without the pairs that contain the first scan of a session (strong drift): %d pairs, measured %.3f, predicted %.3f, ratio %.3f to %.3f' % (good.sum(), R[good].mean(), P[good].mean(), (R / P)[good].min(), (R / P)[good].max()))
for o in rep: print('    ', d['name'][o['i']], d['name'][o['j']], 'r %.3f predicted %.3f old %.1f' % (o['r'], o['predicted'], o['old']))
for k in ('predicted', 'detail', 'noise', 'sharp', 'fb_corr', 'old', 'old_levelled'):
    print('   Spearman of r with %-13s %.2f' % (k, spearmanr(R, [o[k] for o in rep])[0]))
json.dump(rep, open('outputs/1.12/repeat.json', 'w'))

print('\n3. Reward: the average of two scans is better than each of them. Judge: correlation with a third scan of the same place.')
triples = []
for s in dict.fromkeys(session):
    for p in 'ABC':
        k = [i for i in range(n) if session[i] == s and d['place'][i] == p]
        if len(k) == 3: triples.append(k)
wins = {}
for t in triples:
    for ref in t[1:2]:
        others = [i for i in t if i != ref]
        # bring both directions of the two other scans on the reference, raw and levelled in the same way
        imgs = []
        ok = np.ones((500, 500), bool)
        for i in others:
            dy0, dx0 = find_shift(mean[ref], mean[i], 120)
            ys = np.arange(50, 451, 25); sh = []
            moved = move(mean[i], dy0, dx0)
            sh = np.array([find_shift(mean[ref][y - 40:y + 40, 100:-100], moved[y - 40:y + 40, 100:-100], 6) for y in ys])
            row = np.arange(500); py, pxs = (np.polyval(np.polyfit(ys, sh[:, k], 2), row)[:, None] for k in (0, 1))
            yy, xx = np.indices((500, 500))
            cy, cx = yy - py - dy0, xx - pxs - dx0
            ok &= (cy > 5) & (cy < 494) & (cx > 5) & (cx < 494)
            imgs.append([map_coordinates(z[i], [cy, cx], order=3, mode='nearest') for z in (d['zf'], d['zb'])])
        yy, xx = np.where(ok); sl = np.s_[yy.min() + 8:yy.max() - 8, xx.min() + 8:xx.max() - 8]
        both = [(imgs[0][k] + imgs[1][k]) / 2 for k in (0, 1)]
        res = []
        for f, b in (imgs[0], imgs[1], both):
            f, b = f[sl], b[sl]
            o = measure(f, b); o.update(simple(f, b)); o['old'] = quality(f * 1e-9, b * 1e-9)['score']; o['old_lev'] = quality(level(f), level(b))['score']
            fl, bl = level(f), level(b); dy, dx = find_shift(fl, bl, 12); m = (move(fl, -dy / 2, -dx / 2) + move(bl, dy / 2, dx / 2)) / 2
            o['judge'] = corr(m[10:-10, 10:-10], level(mean[ref][sl])[10:-10, 10:-10])
            o['smooth'] = -o['floor']; o['noise'] = -o['noise_nm']; o['detail'] = -o['detail_nm']
            res.append(o)
        print('   ', [str(d['name'][i]) for i in others], 'judge', d['name'][ref], ' '.join('%s %s' % (k, '/'.join('%.3g' % o[k] for o in res)) for k in ('judge', 'old', 'noise_nm', 'sharp', 'detail_nm')))
        for k in ('judge', 'noise', 'detail', 'fb_corr', 'old', 'old_lev', 'sharp', 'rms_nm'):
            wins.setdefault(k, []).extend([res[2][k] > res[0][k], res[2][k] > res[1][k]])
for k, v in wins.items(): print('   average ranked above the single scan by %-8s %d of %d' % (k, sum(v), len(v)))
json.dump({k: [int(sum(v)), len(v)] for k, v in wins.items()}, open('outputs/1.12/reward.json', 'w'))

print('\n4. Wear: change of sharpness with the order of the scans, same place compared with itself')
for s in dict.fromkeys(session):
    for k in ('sharp', 'noise_nm', 'lag_nm'):
        v = col(k)[session == s]; sl, c0 = np.polyfit(np.arange(8), v, 1)
        res = v - np.polyval([sl, c0], np.arange(8)); se = np.sqrt((res ** 2).sum() / 6 / 42)
        print('   %-7s %-9s slope per scan %+.4f +- %.4f' % (s, k, sl, se), end=' ')
    print()

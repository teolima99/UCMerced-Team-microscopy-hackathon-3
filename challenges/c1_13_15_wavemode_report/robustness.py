"""Attack on the stiff/soft separation of 1.13: does it survive another scan direction, another recording, another calibration, another threshold?
Needs the features of ../c1_13_force_segmentation (calibrate.py, extract.py). Prints the tables, writes robustness.json and robustness.png (in this folder)."""
import json, os, sys, cv2, numpy as np
from reader import *
from fio import files, Map, OUT
import feat, calib, regions
from regions import otsu, split, fill
from scipy.ndimage import median_filter, binary_erosion, label
from sklearn.metrics import adjusted_rand_score as ARI
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); FI = files(); R = {}
DEG = ['104.9', '106.0', '106.0', '106.0', '95.4', '95.4', '96.5']; ORDER = [1, 4, 0, 6, 2, 5, 3]     # number in the file name; order of recording (time in the name)
Z = [[np.load(OUT + '/feat_%d_%d.npz' % (i, s)) for s in (0, 1)] for i in range(7)]; M = [Map(f) for f in FI]
SL = [[median_filter(fill(Z[i][s]['slope']), 3) for s in (0, 1)] for i in range(7)]; AD = [[Z[i][s]['adh0'] * M[i].k for s in (0, 1)] for i in range(7)]
TH = [otsu(SL[i][0]) for i in range(7)]; ST = [SL[i][0] > TH[i] for i in range(7)]; P = lambda *a: print(*a, flush=True)
f2 = lambda v: [round(float(q), 2) for q in v]

P('1. SCAN DIRECTION. Threshold from the forward scan, applied to the backward scan; medians soft/stiff in both.')
R['direction'] = []
for i in range(7):
    b = SL[i][1] > TH[i]; r = dict(map=i, ari=ARI(ST[i].ravel(), b.ravel()), share=[ST[i].mean(), b.mean()], slope=[np.median(Z[i][s]['slope'][c]) for s, q in ((0, ST[i]), (1, b)) for c in (~q, q)], adhesion=[np.median(AD[i][s][c]) for s, q in ((0, ST[i]), (1, b)) for c in (~q, q)])
    R['direction'].append(r); P('  map %d ARI %.2f share %.1f / %.1f %% slope fwd %.2f %.2f bwd %.2f %.2f adhesion fwd %.1f %.1f bwd %.1f %.1f' % (i, r['ari'], 100 * r['share'][0], 100 * r['share'][1], *r['slope'], *r['adhesion']))

P('\n2. ANOTHER RECORDING of the same place (registration on the topography only, never on the slope).')
def level(i):
    t = Z[i][0]['topo'] * 1e9; t = t - np.median(t, 1, keepdims=True); t = t - median_filter(t[::4, ::4], 41).repeat(4, 0).repeat(4, 1); return np.clip(t, -40, 120).astype(np.float32)
LV = [level(i) for i in range(7)]
def register(i, j):
    """affine map that brings recording j onto recording i: template match for the start, then correlation maximisation (ECC)"""
    # the stage offsets in the files put every centre within 1.4 um: the match is searched within 40 pixels of it
    k = M[j].size_um / M[i].size_um; b = LV[j] if k == 1 else cv2.resize(LV[j], None, fx=k, fy=k, interpolation=cv2.INTER_AREA); n = b.shape[0]; e = n // 5
    q = cv2.matchTemplate(LV[i], b[e:n - e, e:n - e], cv2.TM_CCOEFF_NORMED); c = (512 - n) // 2 + e; near = np.zeros_like(q); near[max(c - 40, 0):c + 41, max(c - 40, 0):c + 41] = 1; _, _, _, loc = cv2.minMaxLoc(np.where(near > 0, q, -1)); W = np.float32([[1, 0, e - loc[0]], [0, 1, e - loc[1]]])
    mask = cv2.warpAffine(np.ones_like(b, np.uint8), W, (512, 512), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    try: cc, W = cv2.findTransformECC(LV[i], b, W, cv2.MOTION_AFFINE if k == 1 else cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), mask if k < 1 else None, 5)
    except cv2.error: cc = float(q[loc[1], loc[0]])
    return W, cc, k
def bring(v, W, k):
    v = v.astype(np.float32); v = v if k == 1 else cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); w = lambda q: cv2.warpAffine(q, W, (512, 512), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP); return w(v), w(np.ones_like(v)) > .999
R['recordings'] = []
for i, j in ((0, 1), (0, 4), (1, 4), (2, 3), (2, 5), (2, 6), (3, 5), (3, 6), (5, 6), (0, 2), (1, 3), (4, 5), (4, 6)):
    W, cc, k = register(i, j); s, ok = bring(ST[j], W, k); b = s > .5; a = ST[i]; ok &= np.pad(np.ones((500, 500), bool), 6); x, y = a[ok], b[ok]; dice = 2 * (x & y).sum() / (x.sum() + y.sum()); ad, _ = bring(AD[j][0], W, k)
    rand = np.mean([ARI(x, np.roll(b, (d, 2 * d), (0, 1))[ok]) for d in (60, 110, 170)])        # chance level: the same classes, shifted
    lab, n = label(a & ok); hit = [bool(b[lab == q].mean() > .5) for q in range(1, n + 1) if (lab == q).sum() >= 60]; lb, n2 = label(b & ok); hit2 = [bool(a[lb == q].mean() > .5) for q in range(1, n2 + 1) if (lb == q).sum() >= 60]
    r = dict(pair=[i, j], deg=[DEG[i], DEG[j]], corr=float(cc), shift_px=[float(W[0, 2]), float(W[1, 2])], ari=float(ARI(x, y)), shifted=float(rand), dice=float(dice), objects=[sum(hit) + sum(hit2), len(hit) + len(hit2)], threshold_of_other=float(ARI(x, (bring(SL[j][0], W, k)[0] > TH[i])[ok]))); R['recordings'].append(r)
    P('  maps %d (%s) and %d (%s): topography correlation %.2f, same class ARI %.2f (shifted by hand %.2f), Dice of the stiff areas %.2f, objects found again %d of %d; with the threshold of map %d on both %.2f' % (i, DEG[i], j, DEG[j], cc, r['ari'], rand, dice, *r['objects'], i, r['threshold_of_other']))

P('\n   One place in time (order of recording): median slope of the matrix and of the stiff areas, adhesion of the matrix')
R['history'] = [dict(map=i, deg=DEG[i], soft=float(np.median(Z[i][0]['slope'][~ST[i]])), stiff=float(np.median(Z[i][0]['slope'][ST[i]])), adhesion=float(np.median(AD[i][0][~ST[i]]))) for i in ORDER]
def texture(i):
    """spread of the slope inside the matrix away from stiff areas, on the scale of about 0.1 um (fibres), in units of the pixel noise seen between scans"""
    c = binary_erosion(~ST[i], iterations=6); v = [Z[i][s]['slope'] for s in (0, 1)]; h = [median_filter(q, 3) - median_filter(q, 25) for q in v]; return float(np.corrcoef(h[0][c], h[1][c])[0, 1]), float(np.sqrt(max(np.mean(h[0][c] * h[1][c]), 0)))
for r in R['history']:
    r['repeatable_texture'], r['texture_size'] = texture(r['map']); P('   map %d "%s deg" %2g um: matrix %.2f, stiff %.2f, adhesion %.1f nN; fine texture of the matrix slope: forward-backward correlation %.2f, size %.4f' % (r['map'], r['deg'], M[r['map']].size_um, r['soft'], r['stiff'], r['adhesion'], r['repeatable_texture'], r['texture_size']))

P('\n3. CALIBRATION. a divides every slope by the same number and the phase does not enter, so the split itself cannot change. What changes is an absolute threshold and the stiffness.')
R['calibration'] = []
for i in range(7):
    a0 = calib.load(OUT, i)['a']; raw = Z[i][0]['rho_h']; row = []
    for a in (1.0, 1.05, 1.10, 1.15, 1.2):
        s = median_filter(fill(raw / a), 3); o = s > otsu(s); so = np.median((raw / a)[~ST[i]]); row.append((a, float(ARI(o.ravel(), ST[i].ravel())), 100 * float((s > 0.7).mean()), float(M[i].k * so / (1 - so))))
    R['calibration'].append(row); P('  map %d (a used %.3f): ' % (i, a0) + ' | '.join('a %.2f: ARI %.2f, share above slope 0.7 %.1f %%, matrix stiffness %.2f N/m' % q for q in row))

P('\n4. THRESHOLD. Stiff share when the threshold moves between the two class medians (25 %, 50 %, 75 % of the way), by Otsu, and fixed at 0.70 for all maps.')
R['threshold'] = []
for i in range(7):
    s = SL[i][0]; lo, hi = np.median(s[~ST[i]]), np.median(s[ST[i]]); t = [lo + q * (hi - lo) for q in (.25, .5, .75)] + [TH[i], .70]; c = [s > q for q in t]; r = dict(map=i, share=[100 * float(q.mean()) for q in c], ari=[float(ARI(q.ravel(), ST[i].ravel())) for q in c], softer=[bool(np.median(AD[i][0][~q]) > np.median(AD[i][0][q])) for q in c])
    R['threshold'].append(r); P('  map %d share %% ' % i, [round(v, 1) for v in r['share']], ' ARI with Otsu', f2(r['ari']), ' soft more adhesive', r['softer'])

P('\n5. HOW THE SLOPE IS MEASURED. Fit window half as long and 1.5 times as long; peak force matched between the classes.')
R['window'] = []
for i in range(7):
    c = calib.load(OUT, i); xr = np.arange(0, 512, 2); row = []
    for w in ((280, 330), (255, 355), (230, 380)):
        s = np.concatenate([calib.harmonic(feat.to_x(M[i].rows(r, r + 1)[0], M[i])[1], M[i].fw * M[i].nm_per_count, w)[0][None] for r in xr]) / c['a']; s = median_filter(s, 3); q = s > otsu(s); row.append((w[1] - w[0], float(ARI(q.ravel(), ST[i][xr].ravel())), float(np.median(s[~q])), float(np.median(s[q])), 100 * float(q.mean())))
    pk = Z[i][0]['peak0'] * M[i].k; lo, hi = np.percentile(pk[ST[i]], [25, 75]); mt = (pk > lo) & (pk < hi); fm = [float(np.median(Z[i][0]['slope'][mt & q])) for q in (~ST[i], ST[i])]
    R['window'].append(dict(map=i, windows=row, matched_force=fm, force_range=[float(lo), float(hi)])); P('  map %d ' % i + ' | '.join('%d samples: ARI %.2f, slopes %.2f %.2f, share %.1f %%' % q for q in row) + ' | same peak force (%.1f-%.1f nN): slopes %.2f %.2f' % (lo, hi, *fm))

P('\n6. THE TRAP. The same threshold after subtracting the column median (a usual "flattening"): agreement with the untouched map.')
R['detrend'] = []
for i in range(7):
    s = SL[i][0] - np.median(SL[i][0], 0, keepdims=True); q = s > otsu(s); l = SL[i][0] - np.median(SL[i][0], 1, keepdims=True); q2 = l > otsu(l); R['detrend'].append([float(ARI(q.ravel(), ST[i].ravel())), float(ARI(q2.ravel(), ST[i].ravel()))]); P('  map %d column median %.2f, line median %.2f' % (i, *R['detrend'][-1]))

P('\n7. DOES THE TEST SAY "ONE" WHEN THERE IS ONE? Random square crops: without any stiff pixel (truth: one material here) and with 2 to 98 % stiff pixels.')
rng = np.random.default_rng(0); R['crops'] = {}
for kind in ('one', 'two'):
    n = Counter = 0; yes = 0; per = {}; naive = 0
    for i in range(7):
        S = np.pad(np.cumsum(np.cumsum(ST[i].astype(int), 0), 1), ((1, 0), (1, 0))); got = 0
        for _ in range(60000):
            w = int(rng.integers(64, 161)); y, x = rng.integers(0, 512 - w, 2); c = S[y + w, x + w] - S[y, x + w] - S[y + w, x] + S[y, x]; c = c / w ** 2
            if not (c == 0 if kind == 'one' else .02 < c < .98): continue
            q = (slice(y, y + w), slice(x, x + w)); r = split(Z[i][0]['slope'][q], AD[i][0][q], Z[i][1]['slope'][q]); yes += r['two']; n += 1; got += 1; a = per.setdefault(i, [0, 0]); a[0] += r['two']; a[1] += 1; naive += r['share'] > .02
            if got == 60: break
    R['crops'][kind] = dict(n=n, said_two=int(yes), plain_threshold_two=int(naive), per_map={str(k): [int(u) for u in v] for k, v in per.items()}); P('  crops of %s material(s): %d; the report says two in %d (%.1f %%); a plain Otsu threshold puts more than 2 %% of the pixels on each side in %d; per map' % (kind, n, yes, 100 * yes / max(n, 1), naive), per)
# are the 'two' verdicts on crops without stiff pixels wrong? Maps 0 and 1 (same place, hours apart) agree on an object only if it is real
W, _, k = register(0, 1); s1, ok = bring(SL[1][0], W, k); both = []; S = np.pad(np.cumsum(np.cumsum(ST[0].astype(int), 0), 1), ((1, 0), (1, 0)))
for _ in range(60000):
    w = int(rng.integers(64, 161)); y, x = rng.integers(0, 512 - w, 2); q = (slice(y, y + w), slice(x, x + w))
    if S[y + w, x + w] - S[y, x + w] - S[y + w, x] + S[y, x] or not ok[q].all(): continue
    r = split(Z[0][0]['slope'][q], AD[0][0][q], Z[0][1]['slope'][q])
    if r['two']: both.append(float(ARI(r['stiff'].ravel(), (s1[q] > otsu(s1[q])).ravel())))
    if len(both) == 40: break
R['crops']['found_again'] = both; P('  the "wrong" verdicts of map 0: in %d of %d the small second region is found at the same place in map 1 (agreement above 0.3), median agreement %.2f' % (sum(v > .3 for v in both), len(both), np.median(both)))
json.dump(R, open(HERE + '/robustness.json', 'w'), indent=1, default=float)

# figure: the same 5 um place in four recordings, and the matrix slope in order of recording
fig, ax = plt.subplots(1, 5, figsize=(21, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.3]), layout='constrained')
for a, i in zip(ax, (6, 2, 5, 3)): h = a.imshow(Z[i][0]['slope'], vmin=.3, vmax=1, origin='lower', extent=(0, 5, 0, 5)); a.set_title('Recording %d, "%s deg"' % (ORDER.index(i) + 1, DEG[i])); a.set_xlabel('x (um)')
ax[0].set_ylabel('y (um)'); plt.colorbar(h, ax=ax[:4], fraction=.012, pad=.01).set_label('slope (1 = rigid)'); a = ax[4]; n = range(1, 8); H = R['history']
a.plot(n, [r['stiff'] for r in H], 'C3^--', label='stiff areas'); a.plot(n, [r['soft'] for r in H], 'C0-', lw=1, label='matrix')
for q, r in zip(n, H): a.plot(q, r['soft'], 'o', color='C0', mfc='C0' if float(r['deg']) < 100 else 'w', ms=9); a.annotate(r['deg'], (q, r['soft']), (0, -18), textcoords='offset points', ha='center', fontsize=9)
a.set_ylim(.2, 1.2); a.set_xlabel('order of recording (two days)'); a.set_ylabel('median in-contact slope'); a.set_title('Same place, seven recordings'); a.legend(loc='upper center', ncol=2, fontsize=9); fig.savefig(HERE + '/robustness.png', dpi=70)

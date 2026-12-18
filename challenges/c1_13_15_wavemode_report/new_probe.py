"""The methods of 1.13, 1.14 and 1.15, unchanged, on maps that were never used to develop them (Nanosurf's probe WM0.8PTD, SBS-PS blend, 10 and 18 kHz).
Every setting is the one chosen on the PS-LDPE maps; only facts stored in the file are taken from it (height calibration, frequency, resonance).
1 segmentation: the slope threshold against the Gaussian mixture of 1.13; 2 points needed: spline against straight lines, with and without an anti-alias filter, for
adhesion, slope, energy loss and first touch; 3 contact point: the dynamic fit against the usual estimators, agreement between the two scans (no truth exists here).
Usage: python new_probe.py FILE.nhf [...] --out new_probe.json   (about 10 minutes per map on one core)"""
import argparse, json, sys, numpy as np
from reader import *
import feat, calib, methods, regions, run_recon
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter
from scipy.signal import firwin
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score
from sklearn.mixture import GaussianMixture
np.seterr(all='ignore'); P = lambda *a: print(*a, flush=True); med = lambda v: float(np.nanmedian(v))
FEATS = ('slope', 'adh0', 'peak0', 'diss_cal', 'phi_h')          # as in ../c1_13_force_segmentation/segment.py


def maps(path, cal):
    out = []
    for seg in (0, 1):
        m = AnyMap(path, seg); A = {}
        for r in range(0, m.npix, 16):
            n = min(16, m.npix - r); F = feat.features(m.rows(r, r + n).reshape(-1, NPTS), m, cal)
            for k in FEATS: A.setdefault(k, []).append(F[k].reshape(n, m.nx))
        out.append({k: np.concatenate(v) for k, v in A.items()})
    return m, out

def matrix(F):
    """features scaled as in segment.py, smoothed 3 x 3"""
    A = []
    for k in FEATS: v = median_filter(regions.fill(F[k].astype(float)), 3).ravel(); A.append(np.arcsinh((v - np.median(v)) / (np.subtract(*np.percentile(v, [75, 25])) + 1e-9)))
    return np.stack(A, 1)

def segmentation(m, F, res):
    S = regions.split(F[0]['slope'], F[0]['adh0'] * m.k, F[1]['slope']); st = S['stiff'].ravel(); A, B = matrix(F[0]), matrix(F[1]); mu, sd = A.mean(0), A.std(0); Z, Zb = (A - mu) / sd, (B - mu) / sd; rng = np.random.default_rng(0); sub = rng.choice(len(Z), min(30000, len(Z)), replace=False)
    g = {K: GaussianMixture(K, covariance_type='full', n_init=2, random_state=0, max_iter=200).fit(Z[sub]) for K in range(1, 9)}; lab = {K: g[K].predict(Z) for K in g}
    stab = {K: float(np.mean([ARI(*(GaussianMixture(K, n_init=1, random_state=q + 100 * j).fit(Z[h]).predict(Z[::7]) for j, h in enumerate(np.array_split(rng.permutation(len(Z))[:30000], 2)))) for q in range(4)])) for K in range(2, 9)}
    sil = {K: float(silhouette_score(Z[sub[:4000]], KMeans(K, n_init=3, random_state=0).fit_predict(Z[sub[:4000]]))) for K in range(2, 9)}
    best = {K: max(((float(st[lab[K] == c].mean()), float((lab[K] == c)[st].mean())) for c in range(K) if (lab[K] == c).any()), key=lambda q: 2 * q[0] * q[1] / (sum(q) + 1e-9)) for K in range(2, 5)}
    res['segmentation'] = r = dict(two=S['two'], why=S['why'], share=S['share'], threshold=S['threshold'], tests=S['tests'], mixture2_two_scans=float(ARI(lab[2], g[2].predict(Zb))), mixture2_against_threshold=float(ARI(lab[2], st)),
        count=dict(bic=min(g, key=lambda K: g[K].bic(Z[sub])), stability=max([K for K in stab if stab[K] >= .8] or [1]), silhouette=max(sil, key=sil.get)), stiff_class_purity_recall=best)
    if m.topo is not None: t = (m.topo - np.median(m.topo, 1, keepdims=True)).ravel(); r['height_stiff_minus_soft_nm'] = med(t[st]) - med(t[~st])
    P('  1.13 threshold: two materials %s %s, stiff %.1f %%, two scans ARI %.2f | mixture of two: two scans ARI %.2f, against the threshold %.2f | mixture counts %s' % (S['two'], S['why'], 100 * S['share'], S['tests'].get('repeat', np.nan), r['mixture2_two_scans'], r['mixture2_against_threshold'], r['count']))
    P('       best class for the stiff material (purity, recall) by number of classes: %s; tests %s' % ({K: [round(q, 2) for q in v] for K, v in best.items()}, {k: v if isinstance(v, bool) else round(v, 2) for k, v in S['tests'].items()})); return S

def thin(R, s, how, kind='cubic'):
    """every s-th of the p stored points (after a filter on the stored points if asked), back to 612 points; the curve is one period of a periodic motion. 'drop' + cubic is thin() of limit.py"""
    p = R.shape[1]; R = R.astype(float)
    if how == 'filter': h = firwin(20 * s + 1, 1.0 / s, window='hamming'); k = np.zeros(p); np.add.at(k, (np.arange(len(h)) - len(h) // 2) % p, h); R = np.fft.irfft(np.fft.rfft(R, axis=1) * np.fft.rfft(k), p, axis=1)
    k = np.arange(0, p, s); e = 4; t = np.concatenate([k[-e:] - p, k, k[:e] + p]) / p; y = R[:, np.concatenate([k[-e:], k, k[:e]])]; q = np.arange(NPTS) / NPTS
    return (CubicSpline(t, y, axis=1)(q) if kind == 'cubic' else np.stack([np.interp(q, t, v) for v in y])).astype(np.float32)

def points(path, cal, th, ring, res, n=4000, nc=1200):
    """median change of each quantity when fewer points are kept, next to its change between the two scans of the same pixel"""
    rng = np.random.default_rng(0); m = AnyMap(path); rows = np.sort(rng.choice(m.npix, 60, replace=False)); pick = None; R = []
    for seg in (0, 1):
        q = AnyMap(path, seg); w = q.nx * q.nraw; c = np.concatenate([q.curves[r * w:(r + 1) * w].reshape(-1, q.nraw) for r in rows]); pick = rng.choice(len(c), n, replace=False) if pick is None else pick; R.append(c[pick])
    z0 = calib.position(m.fw * m.nm_per_count, cal)[None]; X = lambda Y: feat.to_x(Y, m)[1]; Q = lambda x: run_recon.quantities(x, m, cal)
    def touch(x): x = x[:nc]; return methods.dynamic_fit(x, z0 + x, ring=ring)
    x = [X(thin(v, 1, 'drop')) for v in R]; q0, qb = (Q(v) for v in x); t0, tb = (touch(v) for v in x); keys = ('adhesion_nN', 'slope', 'dissipation_aJ'); soft = q0['slope'] < th; zs = methods._smooth(z0 + x[0][:nc], 5); at = lambda t: zs[np.arange(len(zs)), np.clip(np.round(t).astype(int), 0, methods.L - 1)]
    unit = m.nraw / NPTS          # first touch is given in points of the file
    yard = {k: med(np.abs(q0[k] - qb[k])) for k in keys} | dict(touch_points=med(np.abs(t0 - tb)) * unit, touch_nm=med(np.abs(at(tb) - at(t0)))); res['points'] = dict(points=m.nraw, per_ringing=m.nraw * ring[0] / NPTS, typical={k: med(q0[k]) for k in keys}, two_scans=yard, rows=[])
    P('  1.14 %d points per curve, %.1f per ringing period; change between the two scans: %s' % (m.nraw, res['points']['per_ringing'], {k: round(v, 4) for k, v in yard.items()}))
    for s in (2, 3, 4, 5, 6, 8):
        for how, kind in (('drop', 'linear'), ('drop', 'cubic'), ('filter', 'cubic')):
            y = X(thin(R[0], s, how, kind)); q = Q(y); r = dict(step=s, points=int(np.ceil(m.nraw / s)), recording=how, method=kind, **{k: med(np.abs(q[k] - q0[k])) for k in keys}, **{k + '_p95': float(np.nanpercentile(np.abs(q[k] - q0[k]), 95)) for k in keys}, same_region=float(((q['slope'] > th) == ~soft).mean()))
            r.update({k + '_above': float(np.nanmean(np.abs(q[k] - q0[k]) > yard[k])) for k in keys})
            if kind == 'cubic': t = touch(y); r.update(touch_points=med(np.abs(t - t0)) * unit, touch_nm=med(np.abs(at(t) - at(t0))), touch_nm_p90=float(np.percentile(np.abs(at(t) - at(t0)), 90)), **{'touch_nm_' + g: med(np.abs(at(t) - at(t0))[c[:nc]]) for g, c in (('soft', soft), ('stiff', ~soft))})
            res['points']['rows'].append(r); P('     1 in %d (%3d) %-6s %-6s ' % (s, r['points'], how, kind) + ', '.join('%s %.4f' % (k, r[k]) for k in (*keys, 'touch_points', 'touch_nm', 'touch_nm_soft', 'touch_nm_stiff', 'same_region') if k in r) + ' | above the change between scans: ' + ', '.join('%s %.0f %%' % (k[:5], 100 * r[k + '_above']) for k in keys))

def contact(path, cal, stiff, res, G=48):
    """the same pixels in both scans; every estimator at the settings of report.py / apply_real.py"""
    T = []
    for seg in (0, 1):
        m = AnyMap(path, seg); ry, rx = [np.unique(np.linspace(0, n - 1, G).astype(int)) for n in (m.npix, m.nx)]; x = feat.to_x(np.concatenate([m.rows(r, r + 1)[0][rx] for r in ry]), m)[1]; fp = calib.position(m.fw * m.nm_per_count, cal)[None]; z = fp + x
        if seg == 0: ring = methods.ringing(x, fp, NPTS * m.freq / float(m.attrs['spm_probe_calibration_resonance_frequency']))
        t, u, _, rs = methods.first_touch(x, z, ring[:2]); e = dict(dynamic_fit=t, **{k: methods.APPROACH[k](x, z, nsig=4.0) for k in ('hertz_fit', 'fastest', 'dip_min')}); zs = methods._smooth(z, 5); T.append((e, u, {k: zs[np.arange(len(zs)), np.clip(np.round(v).astype(int), 0, methods.L - 1)] for k, v in e.items()}))
    st = stiff[np.ix_(ry, rx)].ravel(); u = T[0][1]; res['contact'] = r = dict(ringing=ring, uncertainty_samples=med(u), flagged=float((u > 5).mean()), flagged_by_region=dict(soft=float((u > 5)[~st].mean()), stiff=float((u > 5)[st].mean())), before_window=float((T[0][0]['dynamic_fit'] < calib.WIN[0]).mean()), estimators={})
    P('  1.15 ringing period %.1f of 612 samples, quality factor %.0f; uncertainty %.1f samples, flagged %.0f %% (soft %.0f, stiff %.0f); first touch before the slope window in %.0f %%' % (*ring[:2], r['uncertainty_samples'], 100 * r['flagged'], *(100 * v for v in r['flagged_by_region'].values()), 100 * r['before_window']))
    ok = u <= 5
    for k in T[0][0]:
        a, b = T[0][0][k], T[1][0][k]; d = T[0][2][k] - T[0][2]['dynamic_fit']; r['estimators'][k] = q = dict(median=med(a), two_scans_samples=med(np.abs(a - b)), two_scans_nm=med(np.abs(T[0][2][k] - T[1][2][k])), p90_nm=float(np.percentile(np.abs(T[0][2][k] - T[1][2][k]), 90)), unflagged_samples=med(np.abs(a - b)[ok]), rank=float(spearmanr(a, b)[0]), height_minus_fit=[med(d[~st]), med(d[st])])
        P('     %-12s sample %5.1f; two scans differ by %.1f samples (%.1f in curves not flagged), rank correlation %.2f; height minus that of the fit, soft / stiff: %+.1f / %+.1f nm' % (k, q['median'], q['two_scans_samples'], q['unflagged_samples'], q['rank'], *q['height_minus_fit']))
    return ring[:2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('paths', nargs='+'); ap.add_argument('--out', default='new_probe.json'); a = ap.parse_args(); R = {}
    for path in a.paths:
        m = AnyMap(path); known = np.isfinite(m.stored_a); e = calib.estimate(m, feat, step=1); cal = dict(a=m.stored_a, phi=m.stored_phi) if known else dict(a=e['a'], phi=e['phi']); res = R[m.name] = dict(calibration=dict(used=cal, stored=known, stiffest=e))
        P('\n%s: %s, %.0f um, %d points, %.0f kHz | factor used %.3f, phase %.2f deg; stiffest pixels %.3f, %.2f deg (%.0f %% of the map)' % (m.name, m.attrs.get('spm_probe_model_name'), m.size_um, m.nraw, m.freq / 1e3, cal['a'], cal['phi'], e['a'], e['phi'], 100 * e['plateau']))
        m, F = maps(path, cal); S = segmentation(m, F, res); ring = contact(path, cal, S['stiff'], res); points(path, cal, S['threshold'], ring, res); json.dump(R, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__': main()

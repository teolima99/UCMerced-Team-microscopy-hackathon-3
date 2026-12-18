"""Why does the dynamic fit fail on the real curves of WM0.8PTD while independent.py gives it 1.5-1.7 nm there? Nothing is tuned here: the fit is the one of methods.py.
1 size of the signals (peak, dip, ringing) in real and in simulated curves; how many simulated curves look like real ones, and the error of the fit on those alone;
2 the same simulator with push and attraction brought to the size of the real curves (ranges SMALL, chosen by looking at those sizes): error by stiffness, also with the stored phase ignored;
3 on real curves, the fit without its sign conditions: which term comes out with an impossible sign, and whether another tip shape or damping repairs it.
Usage: python why_new_probe.py PS-LDPE_map.nhf WM08_10kHz.nhf WM08_18kHz.nhf   (about 20 minutes, prints only)"""
import inspect, sys, numpy as np
import independent, methods
from independent import AnyMap, N, BANDS
from methods import _lever, _smooth, L
import feat, calib
SMALL = {300: dict(A=(.4, 2.5), D=(8, 16), extra=1.5), 166: dict(A=(.1, .7), D=(3, 7), extra=.5)}          # points per curve: attraction (nN), push into the surface (nm), extra adhesion (nN)
med = lambda v: float(np.median(v)); rng3 = lambda v: '%.1f (%.1f-%.1f)' % tuple(np.percentile(v, [50, 10, 90])); P_ = lambda *a: print(*a, flush=True)
code = inspect.getsource(independent.simulate); assert 'A = r.uniform(.3, 8, n)' in code; ns = dict(vars(independent)); exec(code.replace('A = r.uniform(.3, 8, n)', "A = r.uniform(*lv.get('A', (.3, 8)), n)"), ns); simulate = ns['simulate']


def size(x, P):
    """peak, depth of the dip before it, amplitude of the ringing before contact (nm), after a background linear in the height"""
    h = P[0, 30:180] - P[0, 30:180].mean(); q = np.linalg.lstsq(np.stack([np.ones(150), h], 1), x[:, 30:180].T, rcond=None)[0]; y = x - q[0][:, None] - q[1][:, None] * (P - P[0, 30:180].mean())
    s = _smooth(y, 5); i = s[:, 200:340].argmax(1) + 200; t = np.arange(N)[None]; return s[:, 200:400].max(1), -np.where((t < i[:, None]) & (t > 150), s, np.inf).min(1), y[:, 40:150].std(1) * 2 ** .5

def signs(x, d, ring, power=1.5, a=40, end=L):
    """dynamic_fit without its sign conditions: share of the curves whose best fit has a repulsive 'attraction', a pulling contact, a drag that pushes along the motion; last, share with no solution at all when the signs are required"""
    T = end - a; H, fix = _lever(T, *ring); zs = _smooth(d[:, :L], 5); free = (d - x)[:, a:end] / 100.; out = []
    for i in range(len(x)):
        y = x[i, a:end].astype(float); z = zs[i, a:end]; v = np.gradient(z); best = None; some = False
        for c in range(130 - a, T - 4, 3):
            s = z - z[c]; con = (np.arange(T) >= c) & (s <= 0); h = np.where(con, -s, 0.); own = [H @ h ** power, H @ (np.sqrt(h) * v)]
            for lam in (1.5, 3., 5., 8.):
                B = np.column_stack([fix, free[i], H @ np.where(con, 1., np.exp(-np.clip(s, 0, None) / lam)), *own]); n = np.linalg.norm(B, axis=0) + 1e-12; q = np.linalg.lstsq(B / n, y, rcond=1e-9)[0]; e = ((y - B / n @ q) ** 2).mean(); some |= q[-3] <= 0 < q[-2] and q[-1] <= 0
                if best is None or e < best[0]: best = (e, *q[-3:])
        out.append((*best, some))
    e, a1, a2, a3, ok = np.array(out, float).T; return 100 * (a1 > 0).mean(), 100 * (a2 <= 0).mean(), 100 * (a3 > 0).mean(), 100 * (ok == 0).mean()

def judge(tag, S, k, z, ring):
    x = S['x'][k]; T = {q: S[q][k] for q in ('true', 'zs')}; E = S['E'][k]; t, u, _, res = methods.first_touch(x, z[k], ring); e = np.abs(independent.error(T, t)); line = lambda q: '%.1f / %.1f nm, flagged %.0f %%, no solution %.0f %%' % (med(e[q]), np.percentile(e[q], 90), 100 * (u > 5)[q].mean(), 100 * (res > 50)[q].mean())
    P_('    %s, %d curves: fit error (median / 90 %%) %s' % (tag, len(k), line(np.ones(len(k), bool)))); P_('      up to 300 MPa: %s | above: %s' % tuple(line(q) if q.sum() > 10 else '-' for q in (E < .3, E >= .3)))
    P_('      simple markers: ' + ', '.join('%s %.1f / %.1f nm' % (n, *np.percentile(np.abs(independent.error(T, methods.APPROACH[n](x, z[k], nsig=4.))), [50, 90])) for n in ('dip_min', 'fastest', 'hertz_fit')))


def main(paths):
    for path in paths:
        m = AnyMap(path); slow = m.nraw == N; cal = dict(a=1.1, phi=-3.) if slow else dict(a=m.stored_a, phi=m.stored_phi); fw = m.fw * m.nm_per_count; P = calib.position(fw, cal)[None]; near = N * m.freq / float(m.attrs['spm_probe_calibration_resonance_frequency'])
        iy, ix = (np.linspace(2, n - 3, 20).astype(int) for n in (m.npix, m.nx)); X = feat.to_x(np.concatenate([m.rows(r, r + 1)[0][ix] for r in iy]), m)[1]; ring = methods.ringing(X, P, near)[:2]; soft = calib.harmonic(feat.corrected(X)[0], fw)[0] / cal['a']; soft = soft < (.65 if slow else .86 if m.nraw == 300 else .75)
        real = size(X, P); P_('\n%s\n  real curves: peak %s, dip %s, ringing %s nm (median, 10-90 %%)' % (m.name, *map(rng3, real)))
        t, u, _, res = methods.first_touch(X, P + X, ring); P_('    flagged: soft %.0f %%, stiff %.0f %%; no solution with physical signs: soft %.0f %%, stiff %.0f %%' % tuple(100 * v[g].mean() for v in (u > 5, res > 50) for g in (soft, ~soft)))
        lv = dict(k=m.k, period=near, q=(10, 60) if slow else (30, 130), D=(10, 120) if slow else (5, 40), extra=15 if slow else 5, raw=m.nraw, noise=.07 if slow else .04, **cal)
        S = simulate(9000, 21, fw, lv); sim = size(S['x'], S['P']); like = np.all([(b >= np.percentile(a, 2.5)) & (b <= np.percentile(a, 97.5)) for a, b in zip(real, sim)], 0); P_('  simulator of independent.py: peak %s, dip %s, ringing %s nm; %d of %d curves lie inside the middle 95 %% of the real ones in all three' % (*map(rng3, sim), like.sum(), len(like)))
        if like.sum() > 30: judge('only those', S, np.where(like)[0][:1500], S['z'], ring)
        if not slow:
            S = simulate(1500, 31, fw, lv | SMALL[m.nraw]); sim = size(S['x'], S['P']); P_('  same simulator, signals of the real size: peak %s, dip %s, ringing %s nm' % tuple(map(rng3, sim))); r2 = methods.ringing(S['x'], S['P'], near)[:2]; k = np.arange(len(S['x']))
            judge('height known within 3 %', S, k, S['z'], r2); judge('stored phase ignored on purpose (wrong here)', S, k, calib.position(fw, dict(a=cal['a'], phi=0.))[None] + S['x'], r2)
        j = np.random.default_rng(0).choice(len(X), 120, replace=False)
        for tag, power, r in (('sphere, as in the method', 1.5, ring), ('flat-ended tip', 1., ring), ('cone', 2., ring), ('sphere, ringing damped faster (Q 20)', 1.5, (ring[0], 20))):
            for g, q in (('soft', j[soft[j]]), ('stiff', j[~soft[j]])): P_('  real %s, %s (%d curves): without sign conditions, impossible sign in the attraction %.0f %%, contact force %.0f %%, drag %.0f %%; with them, no solution %.0f %%' % (g, tag, len(q), *signs(X[q], P + X[q], r, power)))


if __name__ == '__main__': main(sys.argv[1:]) if len(sys.argv) > 1 else sys.exit(__doc__)

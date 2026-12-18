"""1.15 against a simulator written separately from sim.py, with physics that the dynamic fit does not contain: two bending modes read by an optical lever, van der Waals
attraction, a contact that relaxes, a sudden release. Truth = first time the gap closes. Three levers, each driven by the free wave of a real map and sampled at that map's rate:
the slow lever of the PS-LDPE maps and Nanosurf's WM0.8PTD at 10 and 18 kHz. The usual estimators are tuned for each lever on separate curves; the dynamic fit keeps its defaults.
Usage: python independent.py PS-LDPE_map.nhf WM08_10kHz.nhf WM08_18kHz.nhf [--out independent.json]   (minutes)"""
import argparse, itertools, json, os, sys, numpy as np
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CH + '/c1_13_15_wavemode_report')
from reader import AnyMap, resample
import methods
N = 612; SUB = 16; BANDS = ((.002, .01), (.01, .05), (.05, .3), (.3, 6.0))


def fine(fw, a, phi):
    """free tip position at SUB points per sample from the first 10 harmonics of the stored free wave"""
    F = np.fft.rfft(fw)[:11] * a * np.exp(-1j * np.arange(11) * np.radians(phi)); pad = np.zeros(N * SUB // 2 + 1, complex); pad[:11] = F; return np.fft.irfft(pad, N * SUB) * SUB

def simulate(n, seed, fw, lv, vdw=True, modes=2, relax=True):
    """lv: a, phi (height calibration), k, period (samples of 612), q (range of the quality factor), D (range of the push into the surface, nm), extra (largest extra adhesion after contact, nN), raw (points per curve), noise (nm)"""
    r = np.random.default_rng(seed); lu = lambda lo, hi: np.exp(r.uniform(np.log(lo), np.log(hi), n)); E = lu(.002, 6); Rt = lu(10, 100) if lv['raw'] == N else lu(8, 30); A = r.uniform(.3, 8, n); s0 = r.uniform(1, 5, n); Ar = A + r.uniform(0, lv['extra'], n)
    hj = np.where(r.random(n) < .5, 0., r.uniform(0, 15, n)); k = lv['k'] * r.uniform(.9, 1.1, n); w1 = 2 * np.pi / (lv['period'] * r.uniform(.97, 1.03, n)); Q = lu(*lv['q']); P = fine(fw, lv['a'], lv['phi']); zs = P.min() + r.uniform(*lv['D'], n)
    m1, c1 = k / w1 ** 2, k / (w1 * Q); k2 = 39.3 * k; w2 = 6.267 * w1; m2, c2 = k2 / w2 ** 2, k2 / (w2 * 40.); opt = 3.47          # second mode of a beam: stiffness, frequency and slope at the end relative to the first
    ch = 4 / 3 * E * np.sqrt(Rt); tau = lu(5, 100); g1 = r.uniform(.2, 1, n) * relax; dt = 1 / SUB; q1, v1, q2, v2, u, hp = np.zeros((6, n)); stuck = np.zeros(n, bool); z_, x_ = np.empty((2, n, N)); tt = np.full(n, np.nan); free = np.zeros(n, bool)
    for step in range(150 * SUB, 2 * N * SUB):
        j = step % (N * SUB); z = P[j] + q1 + q2 * (modes > 1); s = z - zs; stuck = (stuck | (s <= 0)) & (s <= hj); hh = np.maximum(-s, 0) ** 1.5; u = np.where(stuck, (u + hh - hp) / (1 + dt / tau), 0.); hp = hh; g = np.maximum(s, 0)
        F = np.where(stuck, -Ar + ch * (hh + g1 * u), -A / (1 + g / s0) ** 2 if vdw else -A * np.exp(-g / s0))
        if step >= N * SUB:
            if j == 0: free = ~stuck
            if j % SUB == 0: z_[:, j // SUB] = z; x_[:, j // SUB] = q1 + opt * q2 * (modes > 1)
            new = stuck & np.isnan(tt) & free; tt[new] = j / SUB
        v1 = (v1 + dt * (F - k * q1) / m1) / (1 + dt * c1 / m1); q1 = q1 + dt * v1
        if modes > 1: v2 = (v2 + dt * (F - k2 * q2) / m2) / (1 + dt * c2 / m2); q2 = q2 + dt * v2
    t = np.arange(N)[None]; x = x_ + r.uniform(-10, 10, n)[:, None] + r.uniform(-.05, .05, n)[:, None] * (t - 100); p = lv['raw']
    if p == N: x = x + r.normal(size=x.shape) * lv['noise']
    else: i = np.arange(p) * N / p; f = i.astype(int); w = i - f; x = resample(x[:, f] * (1 - w) + x[:, np.minimum(f + 1, N - 1)] * w + r.normal(size=(n, p)) * lv['noise'])          # sampled as the file is, then brought to 612 as the reader does
    ok = free & np.isfinite(tt) & (tt > 135) & (tt < 300) & (x_[:, 200:400].max(1) < 65) & (x_[:, 40:130].std(1) < 7) & np.isfinite(z_).all(1); Pc = P[::SUB][None]
    th = np.gradient(Pc[0]) * N / 360; Pe = Pc * (1 + .03 * r.normal(size=(n, 1))) - th * .5 * r.normal(size=(n, 1))          # the analysis knows the height calibration within 3 % and 0.5 degrees
    return dict(x=x[ok].astype(np.float32), z=(Pe + x)[ok].astype(np.float32), P=Pc, true=z_[ok], zs=zs[ok], tt=tt[ok], E=E[ok], jump=(A / s0 > k)[ok])

def error(S, t): te = np.clip(t, 0, N - 1.001); i = te.astype(int); a = np.arange(len(te)); return S['true'][a, i] * (1 - te + i) + S['true'][a, i + 1] * (te - i) - S['zs']

GRID = dict(dip_min=dict(nsig=(1.5, 2, 3, 4, 6), look=(20, 40, 70)), fastest=dict(nsig=(1.5, 2, 3, 4, 6), look=(20, 40, 70), w=(3, 5, 9)), hertz_fit=dict(step=(1, 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('paths', nargs='+'); ap.add_argument('--out', default='independent.json'); ap.add_argument('--n', type=int, default=3000); a = ap.parse_args(); out = {}; med = lambda v: float(np.median(v))
    for path in a.paths:
        m = AnyMap(path); slow = m.nraw == N; fw = m.fw * m.nm_per_count; x = (m.rows(m.npix // 2, m.npix // 2 + 1)[0] - m.fw[None]) * m.nm_per_count; raw = (m.curves[:m.nx * m.nraw].reshape(-1, m.nraw) - 0.) * m.nm_per_count
        noise = med(np.diff(raw[:, m.nraw // 12:m.nraw // 4], 3, axis=1).std(1) / np.sqrt(20)); lv = dict(a=1.1 if slow else m.stored_a, phi=-3. if slow else m.stored_phi, k=m.k, period=N * m.freq / float(m.attrs['spm_probe_calibration_resonance_frequency']), q=(10, 60) if slow else (30, 130), D=(10, 120) if slow else (5, 40), extra=15 if slow else 5, raw=m.nraw, noise=noise)
        print('\n%s: %d points, %.0f kHz, %.2f N/m, ringing period %.1f of 612 samples, noise %.2f nm' % (m.name, m.nraw, m.freq / 1e3, m.k, lv['period'], noise), flush=True); V = simulate(a.n // 2, 5, fw, lv)
        kw = {k: min((dict(zip(g, v)) for v in itertools.product(*g.values())), key=lambda q: med(np.abs(error(V, methods.APPROACH[k](V['x'], V['z'], **q))))) for k, g in GRID.items()}; print('  tuned on %d other curves: %s' % (len(V['x']), kw)); o = out[m.name] = dict(lever=lv, tuned=kw, cases={})
        for name, law in (('independent', {}), ('close to the fit', dict(vdw=False, modes=1, relax=False))):
            S = simulate(a.n, 11, fw, lv, **law); ring = methods.ringing(S['x'], S['P'], lv['period'])[:2]; t, u, _, _ = methods.first_touch(S['x'], S['z'], ring); d = np.abs(t - S['tt']); c = o['cases'][name] = dict(n=len(t), ring=ring, inside=[float((d < u).mean()), float((d < 2 * u).mean())], flagged=float((u > 5).mean()), est={})
            print('  %s: %d curves, %.0f %% with a jump, ringing found %.1f, Q %.0f; truth inside the stated uncertainty %.0f %%, inside twice %.0f %%; flagged %.0f %%' % (name, len(t), 100 * S['jump'].mean(), *ring, 100 * c['inside'][0], 100 * c['inside'][1], 100 * c['flagged']))
            for k, v in dict(dynamic_fit=t, **{k: methods.APPROACH[k](S['x'], S['z'], **kw[k]) for k in GRID}).items():
                e = error(S, v); rng = np.random.default_rng(0); b = [med(np.abs(e[rng.integers(0, len(e), len(e))])) for _ in range(300)]; c['est'][k] = dict(median=med(np.abs(e)), ci=[float(q) for q in np.percentile(b, [2.5, 97.5])], p90=float(np.percentile(np.abs(e), 90)), bands=[[med(e[q]), med(np.abs(e[q])), int(q.sum())] for q in [(S['E'] >= lo) & (S['E'] < hi) for lo, hi in BANDS] if q.sum() > 10])
                print('    %-12s median error %5.1f nm (95 %% interval %.1f-%.1f), 90 %% below %5.1f | 2-10, 10-50, 50-300 MPa, above: %s' % (k, c['est'][k]['median'], *c['est'][k]['ci'], c['est'][k]['p90'], '  '.join('%+.1f (%.1f)' % tuple(q[:2]) for q in c['est'][k]['bands'])), flush=True)
        json.dump(out, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__': main()

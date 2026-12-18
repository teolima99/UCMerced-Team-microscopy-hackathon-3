"""1.15 on simulated curves driven by the real free waves of the 7 maps. The contact point is FIRST TOUCH (the gap closes; zero indentation).
1 tunes the classical estimators on validation curves; 2 shows how far the end of the jump is from first touch; 3 compares all estimators on the held-out test curves
and on fresh curves by stiffness; 4 changes the laws of the simulator without retraining or retuning; 5 what each contact point does to the elastic modulus;
6 checks the stated uncertainty of the dynamic fit. Usage: python run_sim.py [NTRAIN NTEST] [--reuse: take the networks already trained in FORCE_OUT]"""
import itertools, json, os, sys, time, warnings, numpy as np, torch
warnings.filterwarnings('ignore', category=RuntimeWarning)      # empty stiffness bands of the held-out test
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CH + '/c1_13_force_segmentation/forcelib'); sys.path.insert(0, CH + '/c1_15_contact_point')
from fio import *; import sim, methods, learned
t0 = time.time(); P = lambda *a: print(*a, flush=True); arg = [a for a in sys.argv[1:] if a[0] != '-']; REUSE = '--reuse' in sys.argv
NTR = int(arg[0]) if arg else 40000; NTE = int(arg[1]) if len(arg) > 1 else 5000; NS = 4.0        # NS: threshold level of the dip detectors, in baseline rms
BANDS = ((.002, .01), (.01, .05), (.05, .3), (.3, 6.0)); BN = ['%g-%g MPa' % (1e3 * a, 1e3 * b) for a, b in BANDS]; out = {}
fws = np.stack([Map(f).fw * Map(f).nm_per_count for f in files()]); rng = np.random.default_rng(1); os.makedirs(OUT, exist_ok=True)
TR = sim.simulate(rng, NTR, 'train', fws); VA = sim.simulate(rng, 4000, 'train', fws); TE = sim.simulate(rng, NTE, 'test', fws)
FR = sim.simulate(np.random.default_rng(2), 8000, 'all', fws)          # whole range of stiffness; never used for training or tuning
P('sim time %.0f s; curves with A/lam > k (jump): train %.2f test %.2f fresh %.2f' % (time.time() - t0, *[(S['p']['A'] / S['p']['lam'] > S['p']['k']).mean() for S in (TR, TE, FR)]))
zobs = lambda S: S['Pest'] + S['x']                      # tip height as the analysis sees it (calibration known within 1.5 % and 0.5 deg)
def z_at(S, t):                                           # true (noise-free) tip height at a sample index
    te = np.clip(t, 0, sim.NP - 1.001); i = np.floor(te).astype(int); f = te - i; z = S['zclean']; a = np.arange(len(z)); return z[a, i] * (1 - f) + z[a, i + 1] * f
band = lambda S: [(S['p']['E'] >= a) & (S['p']['E'] < b) for a, b in BANDS]; med = lambda v: float(np.median(v))
def by_band(S, dz): return [(med(dz[m]), med(np.abs(dz[m]))) for m in band(S)]

# ---------------- 1 tuning: every classical estimator against first touch on the validation curves
def tune(fn, name, grid):
    best = None
    for kw in [dict(zip(grid, v)) for v in itertools.product(*grid.values())]:
        e = float(np.mean([q[1] for q in by_band(VA, z_at(VA, fn(VA['x'], zobs(VA), **kw)) - VA['zs'])]))
        if best is None or e < best[0]: best = (e, kw)
    P('  tuned on validation: %-12s %-48s median |height error|, mean of the four stiffness bands: %.1f nm' % (name, best[1], best[0])); return best[1]
P('\n1. TUNING')
KW = dict(threshold=tune(methods.threshold, 'threshold', dict(nsig=(1.5, 2, 3, 4, 6))), dip_min=tune(methods.dip_min, 'dip_min', dict(nsig=(1.5, 2, 3, 4, 6), look=(20, 40, 70))),
          fastest=tune(methods.fastest, 'fastest', dict(nsig=(1.5, 2, 3, 4, 6), look=(20, 40, 70), w=(3, 5, 9))), hertz_fit=tune(methods.hertz_fit, 'hertz_fit', dict(step=(1, 2))),
          dynamic_fit=tune(methods.dynamic_fit, 'dynamic_fit', dict(lams=((2., 4., 7.), (1.5, 3., 5., 8.)), step=(False, True))))
# ---------------- networks
Xn, Xv = [learned.prep(S['x'], zobs(S)) for S in (TR, VA)]; lab = lambda S: np.stack([S['t_on'], S['t_touch']], 1).astype(np.float32)
if REUSE:
    nets = []
    for sd in torch.load(OUT + '/c115_nets.pt')['nets']: n = learned.Net(); n.load_state_dict(sd); nets.append(n)
else:
    nets = [learned.train(Xn, lab(TR), Xv, lab(VA), epochs=25, seed=s, log=P) for s in range(3)]; torch.save(dict(nets=[n.state_dict() for n in nets], nsig=NS), OUT + '/c115_nets.pt')
P('time %.0f s' % (time.time() - t0))
# ---------------- 2 how far is the end of the jump from first touch?
P('\n2. TRUE END OF THE JUMP against TRUE FIRST TOUCH, noise-free, fresh curves that do jump')
S = FR; tj = sim.end_of_jump(S['zclean'], S['P'], S['t_touch']); J = S['p']['A'] / S['p']['lam'] > S['p']['k']; dep = S['zs'] - z_at(S, tj); out['end_of_jump'] = {}
for n, m in zip(BN, band(S)):
    q = np.percentile(dep[m & J], [50, 25, 75]); out['end_of_jump'][n] = [float(v) for v in q]; P('  %-14s the tip is %.1f nm deep (IQR %.1f-%.1f) at the end of the jump, %.1f samples after first touch (n=%d)' % (n, *q, med((tj - S['t_touch'])[m & J]), (m & J).sum()))

# ---------------- 3 all estimators
def run_all(S, name, show=True):
    z = zobs(S); est = {k_: fn(S['x'], z, **KW.get(k_, dict(nsig=NS))) for k_, fn in methods.APPROACH.items()}; mu, sg = learned.ensemble(nets, learned.prep(S['x'], z))
    est['network'] = mu[:, 1]; est['network, start of attraction'] = mu[:, 0]; res = {}
    P('\n%s (n=%d). Error against first touch; height error = true tip height at the estimate minus the true surface.' % (name, len(z)))
    P('  %-30s | %-13s | %-24s | by stiffness %s: median error (median |error|), nm' % ('estimator', 'med |dt|, smp', '|height error| med, p90', ' / '.join(BN)))
    for k_, v in list(est.items()) + [(k_, fn(S['x'], z)[0]) for k_, fn in methods.RETRACT.items()]:
        dz = (z_at(S, v) if k_ in est else v) - S['zs']; dt = med(np.abs(v - S['t_touch'])) if k_ in est else np.nan; b = by_band(S, dz); res[k_] = dict(dt=dt, dz=med(np.abs(dz)), p90=float(np.percentile(np.abs(dz), 90)), bands=b)
        P('  %-30s | %13.1f | %8.1f %8.1f        | %s' % (k_, dt, res[k_]['dz'], res[k_]['p90'], '   '.join('%+.1f (%.1f)' % q for q in b)))
    out[name] = res; return est, mu, sg
P('\n3. ESTIMATORS'); eT, muT, sgT = run_all(TE, 'TEST (stiffness and attraction range never seen in training)'); eF, muF, sgF = run_all(FR, 'FRESH (whole range)')
for j, nm_ in ((0, 'start of attraction'), (1, 'first touch')):
    e = np.abs(muT[:, j] - lab(TE)[:, j]); s = sgT[:, j]; P('  network, %s, test: sigma median %.2f samples; truth inside 1 sigma %.2f (ideal 0.68), inside 2 sigma %.2f (ideal 0.95)' % (nm_, med(s), (e < s).mean(), (e < 2 * s).mean()))
# ---------------- 4 other laws, nothing retrained or retuned
P('\n4. WRONG ASSUMPTIONS')
WRONG = {law: sim.simulate(np.random.default_rng(3), 4000, 'all', fws, law=law) for law in ('vdw', 'cone', 'noextra')}
for law, S in WRONG.items(): run_all(S, 'LAW ' + law)
# ---------------- 5 modulus with h counted from each contact point; tip radius and spring constant known
def static_fit(S, t):
    """usual fit, force = offset + (4/3) E* sqrt(R) h^1.5 from 10 samples after the contact to the turning point"""
    z = methods._smooth(zobs(S), 5); t = np.clip(np.round(t).astype(int), 0, 300); i = np.arange(sim.NP)[None]; h = np.maximum(z[np.arange(len(z)), t][:, None] - z, 0); w = ((i >= t[:, None] + 10) & (i <= 306)).astype(float)
    u = h ** 1.5; n = np.maximum(w.sum(1), 1); um = (u * w).sum(1) / n; ym = (S['x'] * w).sum(1) / n
    return ((u - um[:, None]) * (S['x'] - ym[:, None]) * w).sum(1) / np.maximum(((u - um[:, None]) ** 2 * w).sum(1), 1e-9)
P('\n5. MODULUS read / true, fresh curves, median (IQR), soft bands only: above 50 MPa the lever is too soft to measure it. Static fit | fit with the motion of the lever and the drag'); out['modulus'] = {}
for k_, t in (('true first touch', FR['t_touch']), ('true end of the jump', tj), ('network', eF['network']), ('dynamic_fit', eF['dynamic_fit']), ('hertz_fit', eF['hertz_fit']), ('dip_min', eF['dip_min'])):
    q = [[[float(v) for v in np.percentile((a2 * FR['p']['k'] / (4 / 3 * np.sqrt(FR['p']['R'])) / FR['p']['E'])[m & J], [50, 25, 75])] for m in band(FR)[:2]] for a2 in (static_fit(FR, t), methods.dynamic_fit(FR['x'], zobs(FR), at=t, hertz=True)[1])]
    out['modulus'][k_] = dict(static=q[0], dynamic=q[1]); P('  %-22s %s' % (k_, '   |   '.join('   '.join('%s: %.2f (%.2f-%.2f)' % (n, *v) for n, v in zip(BN, r)) for r in q)))
# ---------------- 6 stated uncertainty of first_touch (floor and change between variants of the model)
P('\n6. STATED UNCERTAINTY of the dynamic fit'); out['uncertainty'] = {}
for n, S_ in [('validation', VA), ('test', TE), ('fresh', FR)] + list(WRONG.items()):
    t, u, _, _ = methods.first_touch(S_['x'], zobs(S_)); d = np.abs(t - S_['t_touch']); q = u > 5; calm = u < 2; out['uncertainty'][n] = [float((d < u).mean()), float((d < 2 * u).mean())]
    P('  %-12s median %.1f samples; truth inside 1 u %.2f, inside 2 u %.2f; 68 %% of the errors below %.1f samples where the variants agree; flagged (u above 5) %.0f %%: median error %.1f against %.1f for the rest' % (n, med(u), (d < u).mean(), (d < 2 * u).mean(), np.percentile(d[calm], 68), 100 * q.mean(), med(d[q]), med(d[~q])))
json.dump(dict(out, tuned={k: {a: b for a, b in v.items()} for k, v in KW.items()}), open(OUT + '/c115_sim.json', 'w'), indent=1)
np.savez(OUT + '/c115_sim_test.npz', t_on=TE['t_on'], t_touch=TE['t_touch'], sig=sgT, mu=muT, nsig=NS, **{k_: v for k_, v in eT.items() if ',' not in k_})
P('total time %.0f s' % (time.time() - t0))

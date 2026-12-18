"""1.15: does the dynamic fit survive physics that it does not know, and how far does its answer move on the real curves when the fit itself is changed?
Part 1, simulated curves with a known first touch. The simulator of sim.py gets effects that no estimator was built, tuned or trained for; their sizes are our choice:
  relax     contact that relaxes (standard linear solid: an extra spring 0.3-5 times the static one, relaxing in 5-200 samples) instead of the simple drag
  film      contact that stiffens with depth (factor 1 + h / h0, h0 = 20-200 nm), as a thin film on a hard support
  rise      the surface rises towards the tip before touch (linear spring 2 E* sqrt(R lam), relaxation time 1-30 samples)
  reach     attraction that reaches 10-30 nm (the fit knows 1.5-8 nm), as an adsorbed water film or charges could give
  backgr    interference fringes (0.2-1.5 nm, period 300-450 nm of height) and drag of the air film (0.2-2 nm) on the signal
  misfit    what the fit leaves unexplained on REAL curves of the 7 maps, aligned to the contact, of the same kind is added to simulated curves
  all       everything together
Part 2, real curves: first touch when one choice of the fit changes (samples used, background, adhesion step, ringing), against the published setting.
Needs the networks of run_sim.py and calib.json (../c1_13_force_segmentation/calibrate.py). Writes c115_stress.json in FORCE_OUT. Usage: python stress.py [curves per case, default 2000]"""
import json, os, sys, numpy as np, torch
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CH + '/c1_13_force_segmentation/forcelib'); sys.path.insert(0, CH + '/c1_15_contact_point')
from fio import *; import sim, methods, learned, feat, calib
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3))); N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; med = lambda v: float(np.median(v)); L = methods.L; SUB = sim.SUB; NP = sim.NP


def run(p, fws):
    """sim._run with the extra effects named in p['law'] (a set of words)"""
    on = p['law']; n = len(p['k']); rng = np.random.default_rng(int(1e6 * p['E'][0]) + n); k = p['k']; w0 = 2 * np.pi / p['Pring']; m = k / w0 ** 2; c = k / (w0 * p['Q'])
    P, drive = sim.free_position(fws, p['file'], p['a'], p['phi'], NP * SUB, k, m, c); zs = P.min(1) + p['D']; ch = (4 / 3) * p['E'] * np.sqrt(p['R']); tv = p['tand'] * NP / (2 * np.pi); dt = 1 / SUB
    g = sim._loguni(rng, .3, 5, n) if 'relax' in on else np.zeros(n); tau = sim._loguni(rng, 5, 200, n); h0 = sim._loguni(rng, 20, 200, n) if 'film' in on else np.full(n, np.inf); ks = 2 * p['E'] * np.sqrt(p['R'] * p['lam']); ts = sim._loguni(rng, 1, 30, n)
    i0 = 150 * SUB; z = P[:, i0].copy(); v = (P[:, i0 + 1] - P[:, i0 - 1]) / (2 * dt); u = np.zeros(n); q = np.zeros(n); eo = np.zeros(n); lim = p['hj'].copy(); stuck = np.zeros(n, bool); rel = np.zeros(n, bool); free = np.zeros(n, bool)
    zr = np.empty((n, NP)); Fr_ = np.empty((n, NP)); Ft = np.empty((n, NP)); touch = np.full(n, np.nan); A, Ar, hj, lam = p['A'], p['Aret'], p['hj'], (rng.uniform(10, 30, n) if 'reach' in on else p['lam'])
    for step in range(i0, 2 * NP * SUB):
        j = step % (NP * SUB); second = step >= NP * SUB
        if j == 0: rel[:] = False
        s = z - zs; was = stuck; new = ~stuck & (s - u <= 0); lim = np.where(new, np.maximum(hj, u + 1), lim); stuck = (stuck | new) & (s <= lim); rel |= was & ~stuck; hp = np.maximum(-s, 0)
        el = ch * hp ** 1.5 * (1 + hp / h0); q = np.where(stuck, q * (1 - dt / tau) + g * (el - eo), 0.0); eo = np.where(stuck, el, 0.0); cd = np.where(stuck, 2 * p['E'] * np.sqrt(p['R'] * (hp + .05)) * tv * ('relax' not in on), 0.0)
        Ff = -A * np.exp(-np.maximum(s - u, 0) / lam); Fn = np.where(rel, -Ar * np.exp(-np.maximum(s - lim, 0) / p['lamr']), 0.0); F = np.where(stuck, -Ar + el + q, np.minimum(Ff, Fn))
        if 'rise' in on: u = np.where(stuck | (j < 100 * SUB) | (j > L * SUB), 0.0, u + dt / ts * (-Ff / ks - u))
        if second:
            if j % SUB == 0: i = j // SUB; zr[:, i] = z; Fr_[:, i] = F; Ft[:, i] = F - cd * v
            if j == 0: free = ~stuck
            t1 = stuck & np.isnan(touch) & free; touch[t1] = j / SUB
        v = (v + dt * (drive[:, j] + F - k * z) / m) / (1 + dt * (c + cd) / m); z = z + dt * v
    return P[:, ::SUB], zr, Fr_, zs, touch, touch, free, Ft


def leftover(x, d, t, ring):
    """real curve minus the dynamic fit at contact sample t, samples 40-306 (same terms as methods.dynamic_fit)"""
    a = 40; T = L - a; H, fix = methods._lever(T, *ring); zz = methods._smooth(d[:, :L], 5)[:, a:].astype(float); fr = (d - x)[:, a:L] / 100; out = np.empty((len(x), T)); tt = np.arange(T)
    for i in range(len(x)):
        s = zz[i] - zz[i, int(t[i]) - a]; con = (tt >= int(t[i]) - a) & (s <= 0); h = np.where(con, -s, 0); v = np.gradient(zz[i]); best = np.inf
        for lam in (1.5, 3., 5., 8.):
            B = np.column_stack([fix, fr[i], H @ np.where(con, 1, np.exp(-np.maximum(s, 0) / lam)), H @ h ** 1.5, H @ (np.sqrt(h) * v)]); r = x[i, a:L] - B @ np.linalg.lstsq(B, x[i, a:L], rcond=None)[0]
            if (r ** 2).sum() < best: best = (r ** 2).sum(); out[i] = r
    return out


# ---------------- real curves
fws = np.stack([Map(f).fw * Map(f).nm_per_count for f in files()]); REAL = []
for fi, f in enumerate(files()):
    m = Map(f); cal = calib.load(OUT, fi); R = np.concatenate([m.rows(r, r + 1)[0][4::16] for r in range(4, 512, 16)]); x = feat.to_x(R, m)[1]; P = calib.position(m.fw * m.nm_per_count, cal); ring = methods.ringing(x[::2], P[None])[:2]
    z = P[None] + x; t, u, _, res = methods.first_touch(x, z, ring); slope = calib.harmonic(feat.corrected(x)[0], m.fw * m.nm_per_count)[0] / cal['a']; REAL.append(dict(x=x, z=z, t=t, u=u, ring=ring, soft=slope < .7, left=leftover(x, z, t, ring)))
out = dict(simulated={}, real={})
# ---------------- part 1
sim._run, sim0 = run, sim._run; nets = []
for sd in torch.load(OUT + '/c115_nets.pt')['nets']: n = learned.Net(); n.load_state_dict(sd); nets.append(n)
tuned = {k: {a: (tuple(b) if isinstance(b, list) else b) for a, b in v.items()} for k, v in json.load(open(OUT + '/c115_sim.json'))['tuned'].items()}
def z_at(S, t): te = np.clip(t, 0, NP - 1.001); i = np.floor(te).astype(int); f = te - i; z = S['zclean']; a = np.arange(len(z)); return z[a, i] * (1 - f) + z[a, i + 1] * f
LEFT = np.concatenate([r['left'] for r in REAL]); LT = np.concatenate([r['t'] for r in REAL]); SOFT = np.concatenate([r['soft'] for r in REAL])
print('1. SIMULATED. Distance from the true undeformed surface in nm, median / 90th percentile; last columns: dynamic fit, soft curves only (2-10 MPa); share of true touch samples inside 1 and 2 stated uncertainties', flush=True)
for name in ('none', 'relax', 'film', 'rise', 'reach', 'backgr', 'misfit', 'all'):
    on = {'relax', 'film', 'rise', 'reach', 'backgr', 'misfit'} if name == 'all' else {name}; rng = np.random.default_rng(7); S = sim.simulate(np.random.default_rng(6), N, 'all', fws, law=on); n = len(S['x']); near = np.ones(n, bool); x = S['x'].copy(); h = S['zclean'] - S['zs'][:, None]; i = np.arange(NP)[None]
    if 'backgr' in on: x += sim._loguni(rng, .2, 1.5, n)[:, None] * np.sin(2 * np.pi * (h / rng.uniform(300, 450, n)[:, None] + rng.random(n)[:, None])) - sim._loguni(rng, .2, 2, n)[:, None] * np.gradient(S['P'], axis=1) / 5 * 100 / (100 + np.maximum(h, 0))
    if 'misfit' in on:
        score = np.abs(LT[None] - S['t_touch'][:, None]) + 1e3 * (SOFT[None] != (S['p']['E'] < .05)[:, None]) + 10 * rng.random((n, len(LT))); pick = score.argmin(1); near = score[np.arange(n), pick] < 20      # a real curve of the same kind (soft, stiff) that touches at nearly the same sample
        j = np.round(i - S['t_touch'][:, None] + LT[pick][:, None]).astype(int) - 40; x += np.where((j >= 0) & (j < LEFT.shape[1]), LEFT[pick[:, None], np.clip(j, 0, LEFT.shape[1] - 1)], 0)
    x = x.astype(np.float32); z = S['Pest'] + x; t, u, _, res = methods.first_touch(x, z); est = dict(dynamic_fit=t, network=learned.ensemble(nets, learned.prep(x, z))[0][:, 1], **{k: methods.APPROACH[k](x, z, **tuned[k]) for k in ('hertz_fit', 'fastest', 'dip_min')})
    row = {k: [med(np.abs(z_at(S, v) - S['zs'])[near]), float(np.percentile(np.abs(z_at(S, v) - S['zs'])[near], 90)), med(np.abs(v - S['t_touch'])[near])] for k, v in est.items()}; soft = near & (S['p']['E'] < .01); d = np.abs(t - S['t_touch'])[near]; e = z_at(S, t) - S['zs']; en = np.abs(e)[near]
    row.update(soft=[med(e[soft]), med(np.abs(e[soft]))], touch_above_surface=med(z_at(S, S['t_touch']) - S['zs']), inside=[float((d < u[near]).mean()), float((d < 2 * u[near]).mean())], not_flagged=[med(en[u[near] <= 5]), float(np.percentile(en[u[near] <= 5], 90))], flagged=float((u[near] > 5).mean()), residual=med(res[near]), n=int(near.sum()), factor68=float(np.quantile(d / u[near], .68)), factor95=float(np.quantile(d / u[near], .95))); out['simulated'][name] = row
    print('  %-7s' % name, ' | '.join('%s %.1f / %.1f' % (k, *row[k][:2]) for k in est), '| soft: bias %+.1f, error %.1f | samples %.1f, inside %.2f %.2f (68 %% within %.1f u, 95 %% within %.1f u), flagged %.0f %%, the others %.1f / %.1f, n %d, residual %.2f nm, touch above surface %.1f nm' % (*row['soft'], row['dynamic_fit'][2], *row['inside'], row['factor68'], row['factor95'], 100 * row['flagged'], *row['not_flagged'], row['n'], row['residual'], row['touch_above_surface']), flush=True)
# ---------------- part 2
CHG = dict(no_background=dict(height=False), cone=dict(power=2.0), quadratic_background=dict(quad=True), start_90=dict(start=90), end_290=dict(end=290), end_275=dict(end=275), adhesion_step=dict(step=True), long_attraction=dict(lams=(1.5, 3., 5., 8., 15., 30.)))
print('\n2. REAL, soft pixels: median shift of first touch in samples (median absolute shift; nm of tip height) for each change of the fit; last: largest shift over all changes, median pixel')
for fi, r in enumerate(REAL):
    q = r['soft']; x, z, t = r['x'][q], r['z'][q], r['t'][q]; zs = methods._smooth(z, 5); a = np.arange(len(z)); at = lambda v: zs[a, np.clip(np.round(v).astype(int), 0, L - 1)]; V = {k: methods.dynamic_fit(x, z, ring=r['ring'], **kw) for k, kw in CHG.items()}
    rl = med(methods.dynamic_fit(x, z, ring=r['ring'], hertz=True, lams=CHG['long_attraction']['lams'])[2]); r0 = med(methods.dynamic_fit(x, z, ring=r['ring'], hertz=True)[2]); V['ringing_5pct'] = methods.dynamic_fit(x, z, ring=(r['ring'][0] * 1.05, r['ring'][1])); sh = np.stack([np.abs(v - t) for v in V.values()]); nm = np.stack([np.abs(at(v) - at(t)) for v in V.values()])
    row = {k: [med(v - t), med(np.abs(v - t)), med(np.abs(at(v) - at(t)))] for k, v in V.items()}; row['stated'] = [med(r['u'][q])]; row['largest'] = [med(sh.max(0)), med(nm.max(0))]; row['depth'] = [float(v) for v in np.percentile(at(t) - z[:, 200:400].min(1), [50, 25, 75])]; row['rms'] = [med(np.sqrt((sh ** 2).mean(0))), med(np.sqrt((nm ** 2).mean(0)))]; row['residual'] = [r0, rl]; row['network'] = med(learned.ensemble(nets, learned.prep(x, z))[0][:, 1] - t); out['real'][fi] = row
    print('  map %d (n=%d)' % (fi, q.sum()), ' | '.join('%s %+.1f (%.1f; %.1f)' % (k, *row[k]) for k in V), '| stated %.1f | largest, median pixel %.1f samples, %.1f nm | depth of the tip at the turning point %.0f nm (%.0f-%.0f) | residual %.2f nm, with long attraction %.2f | network minus fit %+.1f' % (row['stated'][0], *row['largest'], *row['depth'], *row['residual'], row['network']), flush=True)
json.dump(out, open(OUT + '/c115_stress.json', 'w'), indent=1)

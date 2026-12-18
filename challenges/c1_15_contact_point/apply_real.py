"""1.15 on real curves, calibrated height axis. Every 8th pixel of each map (64 x 64 curves, all materials) plus one contiguous 64 x 64 block (for the
agreement between neighbours). The contact is FIRST TOUCH (the gap closes), from methods.first_touch: the contact fit with the motion of the lever, with the
ringing period and quality factor measured on the curves of the same map. Its uncertainty comes from variants of the model. The network (trained on simulated
curves) is a check; the end of the jump (dip minimum) is another point and is only listed. For each map, simulated curves with the same slope and adhesion as
the soft matrix are looked up, to see which distance between the estimators is expected.
Needs run_sim.py (networks), ../c1_13_force_segmentation/calibrate.py and extract.py. Figure: c115_real.png (one map).
Usage: python apply_real.py [file numbers, default all 7]"""
import json, os, sys, numpy as np, torch
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CH + '/c1_13_force_segmentation/forcelib'); sys.path.insert(0, CH + '/c1_15_contact_point')
from fio import *; import feat, calib, methods, learned, sim, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3)))
ck = torch.load(OUT + '/c115_nets.pt'); NS = 4.0; nets = []
for sd in ck['nets']:
    n = learned.Net(); n.load_state_dict(sd); nets.append(n)
S95 = float(np.quantile(np.load(OUT + '/c115_sim_test.npz')['sig'][:, 1], 0.95)); G = 64; SEL = [int(v) for v in sys.argv[1:]] or list(range(7)); FIG = 1 if 1 in SEL else SEL[0]; med = lambda v: float(np.median(v))


def estimate(x, z, ring=(methods.PRING, methods.QRING)):
    t, u, a2, res = methods.first_touch(x, z, ring); mu, sg = learned.ensemble(nets, learned.prep(x, z)); est = dict(first_touch=t, network=mu[:, 1])
    est.update({k: methods.APPROACH[k](x, z, nsig=NS) for k in ('hertz_fit', 'fastest', 'dip_min', 'threshold')}); zs = methods._smooth(z, 5); at = lambda t: zs[np.arange(len(zs)), np.clip(np.round(t).astype(int), 0, methods.L - 1)]
    h = {k: at(v) for k, v in est.items()}; h.update({k: fn(x, z)[0] for k, fn in methods.RETRACT.items()}); nm = np.abs(at(t + 2) - at(t - 2)) / 4          # nm of tip height per sample at the contact
    old = np.hypot(sg[:, 1], np.std([mu[:, 1], est['dip_min'], est['hertz_fit']], 0)); nodip = np.hypot(sg[:, 1], np.std([mu[:, 1], est['hertz_fit']], 0)); nmn = np.abs(at(mu[:, 1] + 2) - at(mu[:, 1] - 2)) / 4
    return dict(x=x, z=z, est=est, h=h, u=u, nm=u * nm, a2=a2, res=res, sg=sg[:, 1], old=old, oldnm=old * nmn, nodip=nodip, nodipnm=nodip * nmn)

def look(x, fw, k, a):
    """slope (1 = rigid) and adhesion (nN) of curves, read as in 1.13"""
    fb = fw - fw[:, 30:147].mean(1, keepdims=True); xc = x - x[:, 30:147].mean(1, keepdims=True); xc = feat.smooth(xc - ((xc[:, 30:147] * fb[:, 30:147]).sum(1) / (fb[:, 30:147] ** 2).sum(1))[:, None] * fb, 9)
    return calib.harmonic(xc, fw[0])[0] / a, -xc[:, 307:].min(1) * k

# simulated curves over the whole range, as a dictionary of what to expect for a given slope and adhesion
fws = np.stack([Map(f).fw * Map(f).nm_per_count for f in files()]); D = sim.simulate(np.random.default_rng(4), 12000, 'all', fws); Ds = estimate(D['x'], D['Pest'] + D['x']); Dq = np.zeros((2, len(D['x'])))
for j in range(7): q = D['p']['file'] == j; Dq[:, q] = look(D['x'][q], D['fw'][q], D['p']['k'][q], D['p']['a_est'][q])

def rough(t):
    p = np.pad(t, 1, mode='edge'); nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]); return med(np.abs(t - np.median(nb, 0))[1:-1, 1:-1])

store = {}; summ = {}
for fi, f in enumerate(files()):
    if fi not in SEL: continue
    cal = calib.load(OUT, fi); ring = None
    for seg in (0, 1):
        m = Map(f, seg); Z = np.load(OUT + '/feat_%d_%d.npz' % (fi, seg)); R = np.concatenate([m.rows(r, r + 1)[0][4::8] for r in range(4, 512, 8)]); slope = Z['slope'][4::8, 4::8].ravel(); ad = Z['adh0'][4::8, 4::8].ravel() * m.k
        d, x, fw = feat.to_x(R, m); P = calib.position(fw, cal); ring = ring or methods.ringing(x[::4], P[None]); A = estimate(x, P[None] + x, ring[:2]); e, h, u = A['est'], A['h'], A['u']; T = e['first_touch']; so, st = slope < 0.7, slope > 0.85
        print('\nFILE %d %s %s  k %.3f N/m, a %.3f, phase %.2f deg, %d curves (soft %d, stiff %d); ringing period %.1f samples, quality factor %.0f, residual before the contact %.2f nm' % (fi, short(f), ('forward', 'backward')[seg], m.k, cal['a'], cal['phi'], len(R), so.sum(), st.sum(), *ring))
        for k in ('first_touch', 'network', 'hertz_fit', 'fastest', 'dip_min', 'threshold', 'retract_zero', 'retract_adhmin', 'retract_dmt'):
            dh = h[k] - h['first_touch']; print('  %-15s sample %s | height minus first touch (nm): median %+.1f (IQR %+.1f..%+.1f)%s' % (k, '%6.1f' % med(e[k]) if k in e else '     -', med(dh), *np.percentile(dh, [25, 75]), '' if k not in e or k == 'first_touch' else ' | |dt| %.1f samples, rank correlation %.2f' % (med(np.abs(e[k] - T)), spearmanr(e[k], T)[0])))
        row = dict(name=short(f), sample=med(T), u=[med(u), med(A['nm'])], old=[med(A['old']), med(A['oldnm'])], nodip=[med(A['nodip']), med(A['nodipnm'])], flagged=float((u > 5).mean()), unfamiliar=float((A['sg'] > S95).mean()), residual=med(A['res']), ring=ring,
                   net=[med(np.abs(e['network'] - T)), float((np.abs(e['network'] - T) < 5).mean())], early=float((T + 2 * u < calib.WIN[0]).mean()), early_soft=float((T + 2 * u < calib.WIN[0])[so].mean()), pull=med(h['retract_adhmin'] - h['first_touch']), zero=med(h['retract_zero'] - h['first_touch']))
        for nm_, q in (('soft', so), ('stiff', st)):
            if q.sum() > 30: row[nm_] = dict(sample=med(T[q]), u=[med(u[q]), med(A['nm'][q])], net=med((e['network'] - T)[q]), jump_depth=med((h['first_touch'] - h['dip_min'])[q]), residual=med(A['res'][q]), E=med(A['a2'][q]) * m.k / (4 / 3 * np.sqrt(10.0)) * 1e3)
        print('  uncertainty per curve, median samples / nm: network with dip minimum and Hertz %.1f / %.1f; dip left out %.1f / %.1f; first touch now %.1f / %.1f; above 5 samples %.0f %%; residual of the fit %.2f nm' % (*row['old'], *row['nodip'], *row['u'], 100 * row['flagged'], row['residual']))
        print('  network: unlike its training %.0f %%, within 5 samples of first touch %.0f %%. First touch + 2 u before the slope window of 1.13 (sample 255): %.1f %% of all curves, %.1f %% of the soft ones' % (100 * row['unfamiliar'], 100 * row['net'][1], 100 * row['early'], 100 * row['early_soft'])); print('  by material:', {q: row[q] for q in ('soft', 'stiff') if q in row})
        c = (np.abs(Dq[0] - med(slope[so])) < .08) & (np.abs(Dq[1] - med(ad[so])) < 2.5); row['expected'] = {}
        for k in ('network', 'hertz_fit', 'fastest', 'dip_min'):
            a_, b_ = (e[k] - T)[so], (Ds['est'][k] - Ds['est']['first_touch'])[c]; row['expected'][k] = [med(a_), med(b_)]
            print('  soft matrix, %-10s minus first touch: real %+.1f samples (IQR %+.1f..%+.1f); simulated curves of the same slope and adhesion (n=%d) %+.1f (10-90 %%: %+.1f..%+.1f)' % (k, med(a_), *np.percentile(a_, [25, 75]), c.sum(), med(b_), *np.percentile(b_, [10, 90])))
        # modulus of the matrix with a 10 nm tip ASSUMED: the same fit with the contact at first touch and forced to the end of the jump
        E2 = med(methods.dynamic_fit(x[so][:1500], A['z'][so][:1500], at=e['dip_min'][so][:1500], ring=ring[:2], hertz=True)[1]) * m.k / (4 / 3 * np.sqrt(10.0)) * 1e3; row['E_jump_end'] = E2; print('  soft matrix, E* (10 nm tip ASSUMED): from first touch %.1f MPa, from the end of the jump %.1f MPa' % (row['soft']['E'], E2))
        if seg == 0:
            B = m.rows(224, 224 + G)[:, 224:224 + G].reshape(-1, NPTS); xb = feat.to_x(B, m)[1]; B = estimate(xb, P[None] + xb, ring[:2])['est']; rng = np.random.default_rng(0); store[fi] = (A, slope, u > 5); fwd = e; summ[fi] = row
            print('  neighbours (contiguous block): median |t - median of 4 neighbours| ' + ', '.join('%s %.2f (random pairs %.2f)' % (k, rough(B[k].reshape(G, G)), med(np.abs(B[k] - rng.permutation(B[k])))) for k in ('first_touch', 'network', 'hertz_fit')))
        else:
            summ[fi]['two_scans'] = {k: [med(np.abs(fwd[k] - e[k])), float(spearmanr(fwd[k], e[k])[0])] for k in ('first_touch', 'network')}; print('  forward against backward scan, same pixels (median |difference|, rank correlation):', summ[fi]['two_scans'], flush=True)
json.dump(summ, open(OUT + '/c115_real.json', 'w'), indent=1)
print('\nSUMMARY forward: file | first touch, sample | uncertainty samples / nm: old recipe, dip left out, now | flagged % | network within 5 samples % | two scans: difference, correlation | soft: end of the jump deeper by nm | E* soft, first touch and end of the jump, MPa')
for k, r in summ.items(): print('  %d | %.1f | %.1f / %.1f, %.1f / %.1f, %.1f / %.1f | %.0f | %.0f | %s | %.1f | %.1f, %.1f' % (k, r['sample'], *r['old'], *r['nodip'], *r['u'], 100 * r['flagged'], 100 * r['net'][1], '%.1f, %.2f' % tuple(r['two_scans']['first_touch']) if 'two_scans' in r else '-', r['soft']['jump_depth'], r['soft']['E'], r['E_jump_end']))
# figure: one 20 um map with both materials
fi = FIG; A, slope, flag = store[fi]; e = A['est']; t = np.arange(NPTS); um = Map(files()[fi]).size_um
fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
for a_, (v, ttl, lab_) in zip(ax[0], ((e['first_touch'], 'Contact (first touch)', 'sample in the period (1 sample = 0.33 us)'), (A['u'], 'Uncertainty of the contact', 'samples'), (slope, 'Material: in-contact slope', 'slope (1 = rigid)'))):
    im = a_.imshow(v.reshape(G, G), vmin=np.percentile(v, 2), vmax=np.percentile(v, 98), extent=(0, um, um, 0)); cb = plt.colorbar(im, ax=a_, fraction=.046); cb.set_label(lab_)
    a_.set_title(ttl); a_.set_xlabel('x (um)'); a_.set_ylabel('y (um)')
rng = np.random.default_rng(4); MK = (('first_touch', 'o', 'first touch, fit with the motion of the lever'), ('network', '^', 'first touch, network'), ('dip_min', 'x', 'end of the jump (dip minimum)'), ('hertz_fit', '+', 'static Hertz fit'))
for a_, sel, ttl in zip(ax[1], (np.where((slope > 0.85) & ~flag)[0], np.where((slope < 0.7) & ~flag)[0], np.where(flag)[0]), ('Stiff area', 'Soft matrix', 'Flagged: uncertainty above 5 samples')):
    for i in rng.choice(sel, min(3, len(sel)), replace=False):
        y = (A['x'][i] - A['x'][i, 40:130].mean()) * Map(files()[fi]).k; l, = a_.plot(t[150:330], y[150:330], lw=.9)
        for k_, mk, _ in MK: a_.plot(e[k_][i], np.interp(e[k_][i], t, y), mk, color=l.get_color(), ms=9)
    a_.set_title(ttl); a_.set_xlabel('sample in the period (approach)'); a_.set_ylabel('force (nN)')
ax[1, 0].legend(handles=[plt.Line2D([], [], color='k', marker=mk, ls='', ms=8, label=nm_) for _, mk, nm_ in MK], fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig(CH + '/c1_15_contact_point/c115_real.png', dpi=80); print('wrote c115_real.png')

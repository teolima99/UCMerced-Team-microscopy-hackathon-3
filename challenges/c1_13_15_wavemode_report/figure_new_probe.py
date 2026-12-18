"""Figure new_probe.png from the results of new_probe.py (two maps) and of ../c1_14_force_reconstruction/limit.py (slow lever).
Usage: python figure_new_probe.py RESULT.json [RESULT.json ...] --slow limit.json"""
import argparse, json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('paths', nargs='+'); ap.add_argument('--slow', required=True); a = ap.parse_args()
R = {k: v for p in a.paths for k, v in json.load(open(p)).items()}; slow = [r for r in json.load(open(a.slow)) if r['map'] == 'PS-LDPE, map 1']; fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for q, k, t in ((ax[0], 'adhesion_nN', 'Adhesion'), (ax[1], 'slope', 'In-contact slope')):
    q.plot([r['step'] for r in slow if r['step'] <= 16], [r[k] / r['repeat'][k] for r in slow if r['step'] <= 16], 'o-', color='0.45', label='slow lever, 4.9 kHz, 612 points')
    for (n, r), c in zip(sorted(R.items()), ('C3', 'C0')):
        P = r['points']
        for how, ls in (('drop', '-'), ('filter', ':')): v = [w for w in P['rows'] if w['method'] == 'cubic' and w['recording'] == how]; q.plot([w['step'] for w in v], [w[k] / P['two_scans'][k] for w in v], 's' + ls, color=c, label='WM0.8PTD, %s kHz, %d points%s' % ('10' if '10kHz' in n else '18', P['points'], ', with filter' if how == 'filter' else ''))
    q.axhline(1, color='k', ls='--', lw=1); q.set(yscale='log', xlabel='one point kept in ...', ylabel='median error / change between two scans', title=t + ': spline from fewer points')
ax[0].text(9, 1.06, 'change between two scans', fontsize=9, va='bottom'); ax[1].legend(fontsize=8, loc='lower right'); q = ax[2]; M = list(zip(('slow lever', '10 kHz', '18 kHz'), (None, *(next(r for n, r in R.items() if ('10kHz' in n) == f) for f in (True, False)))))
for i, (n, r) in enumerate(M[1:]):
    c = r['calibration']; s = c['used']; e = c['stiffest']; q.errorbar([i - .08], [e['a']], yerr=[[e['a'] - e['a_iqr'][0]], [e['a_iqr'][1] - e['a']]], fmt='o', color='C1', ms=9, label='our estimate, stiffest pixels' if i == 0 else None); q.plot([i + .08], [s['a']], 'D', color='k', ms=8, label='stored in the file by Nanosurf' if i == 0 else None); q.text(i, .915, 'phase %.1f / %.1f deg' % (-e['phi'], -s['phi']), ha='center', fontsize=9)
q.set(xticks=[0, 1], xticklabels=['10 kHz map', '18 kHz map'], xlim=(-.5, 1.5), ylim=(.75, .93), ylabel='amplitude factor of the free wave', title='Height calibration'); q.legend(fontsize=9, loc='lower right'); fig.tight_layout(); fig.savefig(os.path.dirname(os.path.abspath(__file__)) + '/new_probe.png', dpi=80)

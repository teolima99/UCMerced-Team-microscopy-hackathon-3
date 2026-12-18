"""Main figure: real scans with their grades, then faults added to one of them. Run after grade_test.py. The two real scans are not picked by eye: they have the highest and the lowest
grade of the 40. With an argument (a file name) it also draws all 40 scans side by side."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import grade_test as G
from core import level

d, D = G.d, G.D; J = json.load(open('outputs/1.12/grade.json')); names = [str(v) for v in d['name']]; score = {k: J['scans'][k]['score'] for k in names}
hi, lo = max(score, key=score.get), min(score, key=score.get); i = names.index(hi); C = np.s_[175:325, 175:325]
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def show(ax, z, t):
    m = ax.imshow(level(z)[C], cmap='gray', vmin=-.55, vmax=.55, origin='lower', extent=(0, 300, 0, 300)); ax.set_title(t, fontsize=12); ax.set_xlabel('nm, along the scan line'); return m


def both(f, b):
    q = G.numbers(f, b); print('score %.1f  sharpness %.2f  correlation %.3f  noise %.3f' % (q['score'], q['sharpness'], q['correlation'], q['noise_nm'])); return 'grade %.0f, sharpness %.2f' % (q['score'], q['sharpness'])


fig, ax = plt.subplots(2, 3, figsize=(14.5, 10), layout='constrained')
for a, k, t in ((ax[0, 0], hi, 'REAL, highest grade of 40: crisp'), (ax[0, 1], lo, 'REAL, lowest grade of 40: smeared sideways')):
    j = names.index(k); m = show(a, d['zf'][j], '%s\n%s' % (t, both(d['zf'][j], d['zb'][j])))
a = ax[0, 2]; T = (0, 1, 2, 4, 8, 16); ch = [J['changed']['as recorded' if t == 0 else 'feedback slower by %d nm' % t] for t in T]
for k, sg, c, l in (('score', 1, '#2a78d6', 'our grade'), ('correlation', 1, '#1baf7a', 'forward-backward correlation'), ('noise_nm', -1, '#eb6834', 'noise number')):
    v = [sg * (q[k] - ch[0][k]) / J['spread'][k] for q in ch]; a.plot(range(len(T)), v, 'o-', lw=2, color=c, label=l)
a.axhline(0, color='#898781', lw=1); a.set_yscale('symlog', linthresh=3); a.set_yticks([-30, -10, -3, 0, 3, 10], ['-30', '-10', '-3', '0', '3', '10']); a.set_xticks(range(len(T)), T); a.set_xlabel('feedback made slower by (nm of travel)'); a.set_ylabel('judged worse   <   0   <   judged better\n(in scan-to-scan spreads)'); a.set_ylim(-60, 200); a.legend(loc='upper left', fontsize=11)
a.set_title('All 40 real scans, smeared more and more:\nonly our grade falls from the first step', fontsize=12)
g0 = None
for a, kw, t in ((None, {}, 'unchanged'), (ax[1, 0], dict(tau=4), 'Feedback slower by 4 nm: grade falls from %.0f'), (ax[1, 1], dict(noise=3), 'Noise x 3: grade falls from %.0f'), (ax[1, 2], dict(radius=20), 'Tip 20 nm rounder: the grade MISSES it (%.0f before),\nsharpness falls from -2.31')):
    D.rng = np.random.default_rng(i); f, b = D.pair(i, **kw); s = both(f, b)
    if a is None: g0 = float(s.split()[1].strip(',')); assert s.endswith('-2.31')
    else: show(a, f, 'SIMULATED on the crisp scan\n%s\n%s' % (t % g0, s))
fig.colorbar(m, ax=ax, label='height (nm)', shrink=.4, location='right'); fig.savefig('challenges/c1_12_afm_quality/grades.png', dpi=100)
if len(sys.argv) > 1:
    fig, ax = plt.subplots(5, 8, figsize=(24, 16), layout='constrained')
    for a, j in zip(ax.ravel(), range(40)): a.imshow(level(d['zf'][j])[C], cmap='gray', vmin=-.55, vmax=.55, origin='lower'); a.set_title('%s  %.0f' % (names[j], score[names[j]])); a.axis('off')
    fig.savefig(sys.argv[1], dpi=60)

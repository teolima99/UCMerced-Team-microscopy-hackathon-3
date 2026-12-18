"""One figure with the main result. Run after real.py and degrade.py."""
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import load
from core import level, find_shift, overlap, undrift

d = load(); real = list(csv.DictReader(open('outputs/1.12/scores.csv')))
deg = json.load(open('outputs/1.12/degraded.json'))
C = dict(zip(['Albert', 'Bob 1', 'Bob 2', 'Diana', 'Clara'], ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#4a3aa7']))
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
fig = plt.figure(figsize=(15, 8.4), layout='constrained')
g = fig.add_gridspec(2, 12)

names = list(d['name']); i, j = names.index('Albert_B_4'), names.index('Albert_B_5')
a, b = level(d['zf'][i]), level(d['zf'][j])
a, b = overlap(a, b, *find_shift(a, b, 40), border=8); b = undrift(a, b)
sl = np.s_[150:300, 150:300]
for k, (z, t) in enumerate([(a, 'Silicon, one scan'), (b, 'Same place, next scan (4 min later)'), ((a - b) / 2 ** .5, 'What is not repeated: noise')]):
    ax = fig.add_subplot(g[0, 4 * k:4 * k + 4]); m = ax.imshow(z[sl], cmap='gray', vmin=-0.5, vmax=0.5, origin='lower', extent=(0, 300, 0, 300))
    ax.set_title(t); ax.set_xlabel('nm'); fig.colorbar(m, ax=ax, label='height (nm)', shrink=.8)

ax = fig.add_subplot(g[1, 0:4])
for s, c in C.items():
    r = [q for q in real if q['session'] == s]
    ax.plot([float(q['line_background_nm']) for q in r], [float(q['old_score']) for q in r], 'o', color=c, label=s)
    ax.plot([float(q['line_background_nm']) for q in r], [float(q['old_score_levelled']) for q in r], 'o', mfc='none', color=c)
ax.set_xlabel('line offsets and drift in the scan, not silicon (nm RMS)'); ax.set_ylabel('first score (0-100)'); ax.legend(ncol=2, fontsize=8)
ax.set_title('The first score followed the drift (filled);\nthe repaired one does not (empty)')

for k, (kind, title, unit) in enumerate([('noise', 'Noise added to real silicon texture', 'noise multiplied by'), ('blunt', 'Worn tip: rounder, or with a flat end', 'rounder: radius added (nm)      flat end: radius (nm)')]):
    ax = fig.add_subplot(g[1, 4 + 4 * k:8 + 4 * k])
    r = [q for q in deg['table'] if q['kind'] == kind]; x = np.arange(len(r) + 1)
    flat = [q for q in deg['table'] if q['kind'] == 'flat tip'] if kind == 'blunt' else []; xf = len(x) + .5 + np.arange(len(flat))
    for m, sg, c, lab in (('noise_nm', 1, '#eb6834', 'noise number'), ('sharp', -1, '#2a78d6', 'sharpness number'), ('fb_corr', -1, '#1baf7a', 'forward-backward correlation'), ('old_score', -1, '#898781', 'first score')):
        ax.plot(x, [0] + [sg * q[m] for q in r], 'o-', lw=2, color=c, label=lab)
        ax.plot(xf, [sg * q[m] for q in flat], 's-', lw=2, color=c)
    ax.axhline(3, color='#c3c2b7', lw=1, ls='--'); ax.set_yscale('symlog', linthresh=3); ax.set_ylim(-1, 70); ax.set_yticks([0, 1, 2, 3, 10, 30], ['0', '1', '2', '3', '10', '30']); ax.set_xticks([*x, *xf], ['1' if kind == 'noise' else '0'] + ['%g' % q['level'] for q in r + flat])
    ax.set_xlabel(unit); ax.set_ylabel('worsening / scan-to-scan spread'); ax.set_title(title)
    if kind == 'noise': ax.legend(fontsize=8)
fig.savefig('challenges/c1_12_afm_quality/c112_quality.png', dpi=130)

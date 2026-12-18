"""Main figure: what is written when the process is as planned and when it has shifted; mean scores below.
Rows: one ring pattern and one bowtie of the official set, the official ring pattern that vanishes in the shifted process,
and the worst of the 60 new patterns in the planned process."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['axes.titlesize'] = 9.5
from matplotlib.colors import ListedColormap

from evaluate import *

here = Path(__file__).parent
settings = json.loads((here / 'settings.json').read_text())
plans = methods(settings)
NAME = next(n for n in plans if n.startswith('Network + '))
UNI = next(n for n in plans if n.startswith('Uniform') and 'drift' in n)
rows = list(csv.DictReader(open(here / 'results.csv')))
worst = min((r for r in rows if r['method'] == NAME and r['split'] == 'fresh'), key=lambda r: float(r['IoU']))
print('worst fresh layout', worst['family'], worst['seed'], worst['IoU'])
gone = [int(r['seed']) for r in rows if r['method'] == NAME and r['split'] == 'official' and r['family'] == 'rings' and float(r['shifted_IoU']) < 0.05]
print('official ring patterns that vanish in the shifted process', gone)
show = [('rings', 101, 'ring pattern'), ('bowtie', 205, 'bowtie'), ('rings', gone[0], 'the one that vanishes'),
        (worst['family'], int(worst['seed']), 'worst as planned')]

colours = ListedColormap(['#f4f4f2', '#b9c3cc', '#d1495b', '#2e6fb7'])    # empty, right, missed, unintended
fig = plt.figure(figsize=(13, 12.6), layout='constrained')
grid = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 1.15])
for k, (family, seed, note) in enumerate(show):
    m = geometry(family, seed)
    u, d = plans[UNI](m), plans[NAME](m)
    ax = grid[k].subgridspec(1, 6).subplots()
    ax[0].imshow(m, cmap='Greys', origin='lower', vmin=0, vmax=1.3)
    ax[0].set_ylabel(f'{note}\n({family} {seed})', fontsize=11)
    ax[0].set_title('Wanted (40 nm field)' if k == 0 else '')
    im = ax[1].imshow(d, cmap='viridis', origin='lower', vmin=0, vmax=CAP)
    ax[1].set_title('Our dose (0 to 4)' if k == 0 else '')
    for a, dose, process, title in ((ax[2], u, NOMINAL, 'Uniform, as planned'), (ax[3], d, NOMINAL, 'OURS, as planned'),
                                    (ax[4], u, SHIFTED, 'Uniform, shifted'), (ax[5], d, SHIFTED, 'OURS, shifted')):
        hit = TwinLitho(process).forward(dose) >= 1
        e = np.where(m > 0, np.where(hit, 1, 2), np.where(hit, 3, 0))
        a.imshow(e, cmap=colours, origin='lower', vmin=0, vmax=3, interpolation='nearest')
        v = score(dose, process, m)['IoU']
        a.set_title((title + '\n' if k == 0 else '') + f'overlap {v:.2f}', fontsize=12, weight='bold' if 'OURS' in title else None)
    for a in ax:
        a.set(xticks=[], yticks=[])
    if k == 0:
        for c, label in ((1, 'right'), (2, 'missed'), (3, 'too much')):
            ax[2].plot([], [], 's', color=colours(c), label=label)
        ax[2].legend(loc='lower center', ncol=3, fontsize=7.5, handletextpad=0.1, columnspacing=0.6)

tol = 'Network, tolerant'
bars = [(UNI, '#c9c9c4', 'uniform dose'), ('Physics 35 (kit)', '#8d99a6', 'physics, kit'),
        (next(n for n in plans if n.endswith('our loss')), '#4f5d6b', 'physics, our loss'), (NAME, '#2e6fb7', 'network + steps'),
        (tol, '#e08e2b', 'network, planned for tolerance')]
tests = [('fresh', 'IoU', '60 new patterns\nas planned'), ('fresh bowties', 'IoU', '20 bowties\nas planned'),
         ('fresh', 'shifted_IoU', '60 new patterns\nSHIFTED process'), ('fresh bowties', 'shifted_IoU', '20 bowties\nSHIFTED process')]
a = fig.add_subplot(grid[4])
for j, (name, colour, label) in enumerate(bars):
    v = [np.mean([float(r[key]) for r in rows if r['method'] == name and r['split'] == s]) for s, key, _ in tests]
    x = np.arange(len(tests)) + (j - 2) * 0.165
    a.bar(x, v, 0.15, color=colour, label=label)
    for xx, vv in zip(x, v):
        a.text(xx, vv + 0.01, f'{vv:.2f}', ha='center', fontsize=10)
a.set(xticks=range(len(tests)), xticklabels=[t[2] for t in tests], ylabel='mean overlap (IoU)', ylim=(0, 1.2))
a.spines[['top', 'right']].set_visible(False)
a.legend(ncol=5, frameon=False, loc='upper center', fontsize=9)
fig.savefig(here / 'result.png', dpi=110)
# one exported recipe: coordinates, dwell times and scan order
from twinlitho_workflows import save_csv
save_csv(here / 'recipe_bowtie205.csv', recipe(plans[NAME](geometry('bowtie', 205)), Settings(), Instrument()))

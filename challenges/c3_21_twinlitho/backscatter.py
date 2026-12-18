"""Robustness test asked by a microscopist: what if the beam also has a micrometre-wide term, electrons that come back from
the silicon? The kit has none (core 2.6 nm, halo 13 nm), so this is NOT the scored benchmark.

Published, 0.5 um PMMA on silicon, kernel exp(-r^2/beta^2): beta 2.0, 2.2 um at 20 keV, 4.0 at 30, 5.8 at 35; strength eta
(energy that comes back / energy deposited on the way in) 0.74, 0.75 at all energies; another source 0.51 (25 keV). See README.

A 40 nm field is 100 times smaller than beta: over one field the term is a constant background,
    exposure = kit exposure + eta * (mean dose within a few micrometres),
which depends on what is written around the field, not on the field. `python backscatter.py` writes backscatter.csv and prints
the tables. `python backscatter.py report` prints them again from the file, `python backscatter.py figure` draws backscatter.png."""
from math import erf, pi, sqrt

from evaluate import *

FIELD = SIZE * PITCH                                   # 40 nm
ETA = {'low': 0.51, 'middle': 0.63, 'high': 0.75}
BETA = (2000.0, 4000.0, 5800.0)                        # nm
PITCH_ARRAY = 60.0                                     # nm, the same field repeated; its 13 nm halo does not reach the next one
SETTINGS = json.loads(Path(__file__).with_name('settings.json').read_text())
OURS, UNI, UNI_T, KIT = 'Network + 10', 'One uniform dose (4)', 'One uniform dose, tuned again', 'Physics, kit'


def covered(side, beta, corner=False):
    """Share of the long-range kernel that falls inside a written square of this side, seen from its centre (or corner)."""
    return (erf(side / beta) / 2) ** 2 if corner else erf(side / 2 / beta) ** 2


class World:
    """exposure = scale * local + own * mean(dose of the field) + pads. `own`: the field repeated around itself."""
    def __init__(self, own=0.0, pads=0.0, scale=1.0):
        self.own, self.pads, self.scale = own, pads, scale

    def background(self, dose):
        return self.own * float(np.mean(dose)) + self.pads

    def iou(self, dose, m, gain=1.0):
        e = gain * (self.scale * TWIN.forward(dose) + self.background(dose))
        return metrics(e >= 1, m, PITCH)['IoU']

    def density_correction(self, dose, cap=CAP):
        """One factor for the whole field, so that the old threshold contour is the contour again."""
        k = (1 - self.pads) / (self.scale + self.own * float(np.mean(dose)))
        return np.clip(k * dose, 0, cap)

    def refine(self, dose, m):
        """The same ten steps as the published method, with the long-range term in the model."""
        d, t = t32(dose).requires_grad_(True), t32(m)
        adam = torch.optim.Adam([d], lr=SETTINGS['refine_rate'], betas=(0.8, 0.99))
        for _ in range(SETTINGS['refine_steps']):
            e = self.scale * expose(d, P0) + self.own * d.mean() + self.pads
            loss = iou_loss(e, t, SETTINGS['refine_sharp']).sum()
            adam.zero_grad()
            loss.backward()
            adam.step()
            with torch.no_grad():
                d.clamp_(0, CAP)
        return d.detach()[0].numpy()


def worlds(eta):
    array = eta * (FIELD / PITCH_ARRAY) ** 2
    return {'no long-range term (the kit)': World(),
            'field alone': World(own=eta * FIELD ** 2 / (pi * 4000.0 ** 2)),
            'large array, centre': World(own=array),
            'large array, corner': World(own=array / 4),
            'half of the surroundings exposed at dose 1': World(pads=eta / 2),
            # the threshold was measured on a large pad, which includes the long-range term: an isolated field gets less
            'field alone, dose scale from a large pad': World(scale=1 / (1 + eta))}


def tuned_level(world):
    """The best single uniform dose for this world, on the 30 tuning patterns of evaluate.py."""
    cases = [geometry(f, s) for f in FAMILIES for s in range(1000, 1010)]
    levels = np.arange(0.4, 4.01, 0.1)
    return float(levels[np.argmax([np.mean([world.iou(uniform(m, v), m) for m in cases]) for v in levels])])


def run():
    cases = [(f, s) for f in (*FAMILIES, 'bowtie') for s in range(5000, 5020)]          # never used before
    sets = {e: worlds(v) for e, v in ETA.items()}
    level = {(e, w): tuned_level(x) for e, ws in sets.items() for w, x in ws.items()}
    rows = []
    for f, s in cases:
        m = geometry(f, s)
        blind = {OURS: refined(m, 0, SETTINGS['refine_steps'], SETTINGS['refine_rate'], SETTINGS['refine_sharp']).astype(float),
                 UNI: uniform(m, SETTINGS['uniform']).astype(float), KIT: TWIN.inverse(m)[0]}
        for e, ws in sets.items():
            for w, x in ws.items():
                def add(method, plan, dose):
                    rows.append(dict(family=f, seed=s, eta=e, world=w, method=method, plan=plan, background=x.background(dose),
                                     mean_dose=float(np.mean(dose)), at_cap=float((dose > CAP - 1e-3).sum() / m.sum()), IoU=x.iou(dose, m),
                                     IoU_gain_low=x.iou(dose, m, 0.9), IoU_gain_high=x.iou(dose, m, 1.1)))
                for n, d in blind.items():
                    add(n, 'without the term', d)
                    add(n, 'density correction', x.density_correction(d))
                    add(n, 'density correction, no dose limit', x.density_correction(d, np.inf))
                    y = sets['middle'][w]
                    add(n, 'density correction, strength 0.63 assumed', y.density_correction(d))
                add(OURS, 'term in the model', x.refine(x.density_correction(blind[OURS]), m))
                y = sets['middle'][w]
                add(OURS, 'term in the model, strength 0.63 assumed', y.refine(y.density_correction(blind[OURS]), m))
                add(UNI_T, f'level {level[e, w]:.1f}', uniform(m, level[e, w]).astype(float))
                if w == 'large array, corner':             # the whole array written with the plan of its centre
                    c = ws['large array, centre']
                    for n, d in blind.items():
                        add(n, 'planned for the centre', c.density_correction(d))
    with open(Path(__file__).with_name('backscatter.csv'), 'w', newline='') as h:
        w = csv.DictWriter(h, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    return rows


def check_neighbours():
    """In the array the next field starts 60 nm away. Is its 13 nm halo, left out above, really negligible?"""
    from scipy.ndimage import gaussian_filter
    n, a, b = int(PITCH_ARRAY / PITCH), [], []
    for f, s in [(f, s) for f in FAMILIES for s in range(5000, 5020)]:
        m = geometry(f, s)
        dose = refined(m, 0, SETTINGS['refine_steps'], SETTINGS['refine_rate'], SETTINGS['refine_sharp']).astype(float)
        tile = np.zeros((n, n))
        tile[:SIZE, :SIZE] = dose
        around = np.tile(tile, (5, 5))
        around[2 * n:2 * n + SIZE, 2 * n:2 * n + SIZE] = 0
        extra = NOMINAL.fraction * gaussian_filter(around, NOMINAL.halo / PITCH, mode='constant')[2 * n:2 * n + SIZE, 2 * n:2 * n + SIZE]
        a.append(extra[m > 0].max())
        b.append(metrics(TWIN.forward(dose) + extra >= 1, m, PITCH)['IoU'])
    print(f'Halo of the neighbouring fields in the array, left out: at most {max(a):.3f} of the threshold on a target; '
          f'with it the plan without any long-range term scores {np.mean(b):.3f}')


def figure():
    """Rows picked by rule: the new pattern with the median and the one with the lowest overlap without the term."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rows = list(csv.DictReader(open(Path(__file__).with_name('backscatter.csv'))))
    name = 'half of the surroundings exposed at dose 1'
    world, guess = worlds(ETA['high'])[name], worlds(ETA['middle'])[name]
    part = sorted((r for r in rows if r['eta'] == 'high' and r['world'] == name and r['method'] == OURS
                   and r['plan'] == 'without the term' and r['family'] != 'bowtie'), key=lambda r: float(r['IoU']))
    colours = ListedColormap(['#f4f4f2', '#b9c3cc', '#d1495b', '#2e6fb7'])
    fig = plt.figure(figsize=(13, 8.8), layout='constrained')
    grid = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.25])
    for k, (r, note) in enumerate(((part[len(part) // 2], 'median'), (part[0], 'worst'))):
        f, s = r['family'], int(r['seed'])
        m = geometry(f, s)
        d, u = refined(m, 0, SETTINGS['refine_steps'], SETTINGS['refine_rate'], SETTINGS['refine_sharp']).astype(float), uniform(m, 4.0).astype(float)
        ax = grid[k].subgridspec(1, 6).subplots()
        ax[0].imshow(m, cmap='Greys', origin='lower', vmin=0, vmax=1.3)
        ax[0].set_ylabel(f'{note} of 60\n({f} {s})', fontsize=11)
        ax[0].set_title('Wanted (40 nm field)' if k == 0 else '', fontsize=10)
        for a, w, dose, title in ((ax[1], World(), d, "OURS, kit's beam"), (ax[2], world, u, 'Uniform, wide term'),
                                  (ax[3], world, d, 'OURS, wide term ignored'), (ax[4], world, world.density_correction(d), 'OURS, corrected'),
                                  (ax[5], world, guess.density_correction(d), 'OURS, strength 16 % low')):
            hit = TWIN.forward(dose) + w.background(dose) >= 1
            a.imshow(np.where(m > 0, np.where(hit, 1, 2), np.where(hit, 3, 0)), cmap=colours, origin='lower', vmin=0, vmax=3, interpolation='nearest')
            a.set_title((title + '\n' if k == 0 else '') + f'overlap {w.iou(dose, m):.2f}', fontsize=10)
        for a in ax:
            a.set(xticks=[], yticks=[])
    ax = fig.add_subplot(grid[2])
    places = [('field alone', 'field alone'), ('large array, centre', 'centre of a large array\n(field every 60 nm)'),
              (name, 'half of the surroundings\nexposed at dose 1')]
    bars = [(UNI, 'without the term', '#c9c9c4', 'uniform dose, wide term ignored'), (UNI, 'density correction', '#8d99a6', 'uniform dose, corrected'),
            (OURS, 'without the term', '#d1495b', 'ours, wide term ignored'), (OURS, 'density correction', '#2e6fb7', 'ours, dose corrected, strength known'),
            (OURS, 'density correction, strength 0.63 assumed', '#8fb6dd', 'ours, corrected, strength only guessed (0.63)')]
    for j, (n, plan, colour, label) in enumerate(bars):
        v = np.array([[np.mean([float(r['IoU']) for r in rows if (r['eta'], r['world'], r['method'], r['plan']) == (e, w, n, plan)
                                and r['family'] != 'bowtie']) for e in ('low', 'high')] for w, _ in places])
        x, low, high = np.arange(len(places)) + (j - 2) * 0.17, v.min(1), v.max(1)
        ax.bar(x, low, 0.15, color=colour, label=label)
        ax.errorbar(x, low, yerr=[0 * low, high - low], fmt='none', ecolor='#333333', capsize=4, lw=1.2)
        for a, lo, hi in zip(x, low, high):
            ax.text(a, hi + 0.015, f'{lo:.2f}' if f'{lo:.2f}' == f'{hi:.2f}' else f'{lo:.2f}-{hi:.2f}', ha='center', fontsize=9.5)
    ax.set(xticks=range(len(places)), xticklabels=[p[1] for p in places], ylabel='mean overlap (IoU), 60 new patterns', ylim=(0, 1.3))
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc='upper center', fontsize=9)
    fig.savefig(Path(__file__).with_name('backscatter.png'), dpi=110)


def show(rows):
    print('Share of the long-range kernel inside a written square, seen from the centre (times eta and mean dose = background)')
    for side in (40, 1000, 4000, 10000, 20000):
        print(f'  side {side / 1000:5.2f} um: ' + ', '.join(f'beta {b / 1000:.1f} um {covered(side, b):.5f}' for b in BETA))
    print(f'  largest change of the background across one 40 nm field, at the edge of a large array: '
          f'{FIELD / (sqrt(pi) * BETA[0]):.3f} of its full value (beta 2 um), {FIELD / (sqrt(pi) * BETA[1]):.3f} (4 um)')
    keys = list(dict.fromkeys((r['eta'], r['world'], r['method'], r['plan']) for r in rows))
    for e in ETA:
        print(f'\n===== eta {ETA[e]}: mean IoU, 60 new patterns | 20 bowties | new patterns with gain 10 % low, 10 % high | background '
              '| points at the dose limit / target points | patterns below 0.05, and below uniform 4 without the term')
        for w in dict.fromkeys(k[1] for k in keys):
            print(w)
            here = [r for r in rows if r['eta'] == e and r['world'] == w]
            ref = {(r['family'], r['seed']): float(r['IoU']) for r in here if r['method'] == UNI and r['plan'] == 'without the term'}
            for k in keys:
                if k[0] != e or k[1] != w:
                    continue
                part = [r for r in here if (r['method'], r['plan']) == k[2:]]
                new, bow = [r for r in part if r['family'] != 'bowtie'], [r for r in part if r['family'] == 'bowtie']
                a = lambda p, c: np.mean([float(r[c]) for r in p])
                print(f"  {k[2]:30}{k[3]:42} {a(new, 'IoU'):.3f} | {a(bow, 'IoU'):.3f} | {a(new, 'IoU_gain_low'):.3f} {a(new, 'IoU_gain_high'):.3f}"
                      f" | {a(new, 'background'):.3f} | {a(new, 'at_cap'):.2f} | {sum(float(r['IoU']) < 0.05 for r in new):2d} "
                      f"{sum(float(r['IoU']) < ref[r['family'], r['seed']] for r in new):2d}")


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if mode == 'figure':
        figure()
    else:
        show(run() if mode == 'run' else list(csv.DictReader(open(Path(__file__).with_name('backscatter.csv')))))
        check_neighbours()

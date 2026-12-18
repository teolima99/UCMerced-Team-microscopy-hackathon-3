"""Compare all methods. `python evaluate.py val` tunes the few free settings; `python evaluate.py test` scores once.

Doses are always planned for the nominal process. Times are CPU time of one thread."""
import csv
import json
import sys
from dataclasses import replace
from time import process_time

from scipy.ndimage import convolve1d

from litho import *
from twinlitho import PRESETS, TwinLitho, geometry, metrics
from twinlitho_workflows import Instrument, Settings, recipe

torch.set_num_threads(1)
NOMINAL = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)                  # the two processes of the kit benchmark
SHIFTED = replace(NOMINAL, dx=4, dy=0, gain=0.87, core=1.35)
P0 = vector(NOMINAL)[None]
TWIN = TwinLitho(NOMINAL)
FAMILIES = ('lines', 'dots', 'rings')


def t32(a):
    return torch.tensor(a, dtype=torch.float32)[None]


# ---- the kit's own ML baseline, with the same random numbers as its notebook
def kit_features(m):
    adj = TWIN.adjoint(m)
    ctx = convolve1d(convolve1d(m, TWIN.core, axis=0, mode='constant'), TWIN.core, axis=1, mode='constant')
    return np.stack([np.ones_like(m), m, adj, ctx, adj**2, m * adj], -1).reshape(-1, 6)


def kit_train():
    rng = np.random.default_rng(2026)
    rng.normal(size=(2, 80, 80)), rng.normal(0, 0.04, 140)
    xs, ys = [], []
    for f in FAMILIES:
        for s in range(12):
            m = geometry(f, s)
            ids = rng.choice(m.size, size=1800, replace=False)
            xs.append(kit_features(m)[ids])
            ys.append(TWIN.inverse(m)[0].ravel()[ids])
    x, y = np.concatenate(xs), np.concatenate(ys)
    return np.linalg.solve(x.T @ x / len(x) + np.diag([0, 1, 1, 1, 1, 1]) * 0.005, x.T @ y / len(x))


W = kit_train()
NET = DoseNet()
NET.load_state_dict(torch.load(Path(__file__).with_name('dosenet.pt'), map_location='cpu'))
NET.eval()


def kit_ml(m):
    return np.clip((kit_features(m) @ W).reshape(m.shape), 0, CAP)


def net(m, tol, p=P0):
    with torch.no_grad():
        return NET(t32(m), p, torch.tensor([float(tol)]))


def refined(m, tol, steps, rate, sharp=20, p=P0):
    return optimise(t32(m), p, net(m, tol, p), tol, steps, rate, contrast=(sharp, sharp))[0].numpy()


def physics(m, tol, steps, rate=0.05, sharp=20):
    """Our loss without any network, from the kit's 35-step solution; soft threshold sharpened on the way."""
    return optimise(t32(m), P0, t32(TWIN.inverse(m)[0]), tol, steps, rate, contrast=(4, sharp))[0].numpy()


def uniform(m, level):
    """Dose on the target only, written where the known drift brings it back (the kit's uniform dose ignores it)."""
    return undrift(t32(level * m), P0)[0].numpy()


def score(dose, process, m):
    return metrics(TwinLitho(process).forward(dose) >= 1, m, PITCH)


def random_processes(n, seed, only=None):
    """Processes nobody planned for, uniform in the tolerance box; `only` keeps one group of parameters."""
    q = perturb(P0.expand(n, 6), torch.ones(n), torch.Generator().manual_seed(seed))
    if only is not None:
        keep = torch.zeros(6, dtype=torch.bool)
        keep[list(only)] = True
        q = torch.where(keep, q, P0)
    return q


def spread_iou(dose, m, qs):
    e = expose(t32(dose).expand(len(qs), -1, -1), qs)
    return hard_iou(e, t32(m).expand(len(qs), -1, -1)).mean().item()


def validate():
    cases = [geometry(f, s) for f in FAMILIES for s in range(1000, 1010)]
    qs = random_processes(32, 11)
    def show(name, f):
        tick = process_time()
        doses = [f(m) for m in cases]
        ms = 1e3 * (process_time() - tick) / len(cases)
        print(f'{name:38} planned {np.mean([score(d, NOMINAL, m)["IoU"] for d, m in zip(doses, cases)]):.3f}  '
              f'perturbed {np.mean([spread_iou(d, m, qs) for d, m in zip(doses, cases)]):.3f}  {ms:.0f} ms', flush=True)
    for level in (1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0):
        show(f'uniform {level}', lambda m: uniform(m, level))
    for tol in (0, 0.25, 0.5, 0.75, 1):
        show(f'network, tolerance {tol}', lambda m: net(m, tol)[0].numpy())
    for sharp in (20, 40):
        for rate in (0.01, 0.03):
            for steps in (5, 10):
                show(f'network + {steps}, rate {rate}, sharp {sharp}', lambda m: refined(m, 0, steps, rate, sharp))
    show('network + 10, rate 0.03, tol 1', lambda m: refined(m, 1, 10, 0.03))
    for sharp in (20, 40):
        for steps, rate in ((100, 0.1), (300, 0.03), (300, 0.05)):
            show(f'physics {steps}, rate {rate}, sharp {sharp}', lambda m: physics(m, 0, steps, rate, sharp))
    show('physics 300, rate 0.05, tol 1', lambda m: physics(m, 1, 300))


def methods(settings):
    level, rate, long_rate = settings['uniform'], settings['refine_rate'], settings['physics_rate']
    k, n = settings['refine_steps'], settings['physics_steps']
    true = vector(SHIFTED)[None]
    return {
        'Uniform 1.6 (kit)': lambda m: 1.6 * m,
        f'Uniform {level}, drift corrected': lambda m: uniform(m, level),
        'Physics 35 (kit)': lambda m: TWIN.inverse(m)[0],
        'ML (kit)': kit_ml,
        'ML + 5 (kit)': lambda m: TWIN.inverse(m, steps=5, initial=kit_ml(m))[0],
        f'Physics {n}, our loss': lambda m: physics(m, 0, n, long_rate, settings['physics_sharp']),
        'Network': lambda m: net(m, 0)[0].numpy(),
        f'Network + {k}': lambda m: refined(m, 0, k, rate, settings['refine_sharp']),
        'Network, tolerant': lambda m: net(m, 1)[0].numpy(),
        f'Network, tolerant + {k}': lambda m: refined(m, 1, k, rate, settings['refine_sharp']),
        'Network told the shifted process': lambda m: net(m, 0, true)[0].numpy(),
    }


def test():
    settings = json.loads(Path(__file__).with_name('settings.json').read_text())
    plans = methods(settings)
    layouts = {
        'official': [(f, s) for f in FAMILIES for s in range(100, 104)],
        'official bowties': [('bowtie', s) for s in range(200, 208)],
        'fresh': [(f, s) for f in FAMILIES for s in range(3000, 3020)],
        'fresh bowties': [('bowtie', s) for s in range(3000, 3020)],
    }
    groups = {'all': None, 'drift only': (4, 5), 'gain only': (3,), 'scattering only': (0, 1, 2)}
    conditions = {k: random_processes(64, 77, v) for k, v in groups.items()}
    net(geometry('lines', 0), 0)                                             # warm-up before timing
    rows = []
    for split, cases in layouts.items():
        for family, seed in cases:
            m = geometry(family, seed)
            for name, plan in plans.items():
                tick = process_time()
                dose = plan(m)
                ms = 1e3 * (process_time() - tick)
                a, b = score(dose, NOMINAL, m), score(dose, SHIFTED, m)
                hit = TwinLitho(NOMINAL).forward(dose) >= 1
                row = dict(split=split, family=family, seed=seed, method=name, ms=ms, mean_dose=float(dose.mean()),
                           target_px=int(m.sum()), missed_px=int((~hit & (m > 0)).sum()),
                           extra_px=int((hit & (m == 0)).sum()), **a,
                           shifted_IoU=b['IoU'], shifted_edge_nm=b['edge_nm'])
                for g, qs in conditions.items():
                    row['IoU ' + g] = spread_iou(dose, m, qs)
                for t in (0.01, 0.03, 0.05, 0.1) if name.startswith('Network + ') else ():
                    r = recipe(dose, Settings(), Instrument(tick=t, min=t))
                    row[f'tick{t}_IoU'] = score(np.array(r['delivered_dose']), NOMINAL, m)['IoU']
                    row.update({f'tick{t}_{a}': r[b] for a, b in
                                (('us', 'estimated_us'), ('rmse', 'rmse'), ('skipped', 'skipped'), ('clipped', 'clipped'))})
                rows.append(row)
        print(split, 'done', flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(Path(__file__).with_name('results.csv'), 'w', newline='') as h:
        w = csv.DictWriter(h, keys)
        w.writeheader()
        w.writerows(rows)
    report(rows)


def report(rows):
    def mean(split, name, key):
        return np.nanmean([float(r[key]) for r in rows if r['split'] == split and r['method'] == name])
    names = list(dict.fromkeys(r['method'] for r in rows))
    for big, bow in (('official', 'official bowties'), ('fresh', 'fresh bowties')):
        print(f'\n{big:34} held-out  edge nm  no contour | bowties  edge nm | shift: held-out  bowties | ms   dose')
        for n in names:
            gone = sum(not np.isfinite(float(r['edge_nm'])) for r in rows if r['split'] == big and r['method'] == n)
            print(f"{n:34} {mean(big, n, 'IoU'):.3f}     {mean(big, n, 'edge_nm'):.2f}     {gone:2d}         | "
                  f"{mean(bow, n, 'IoU'):.3f}    {mean(bow, n, 'edge_nm'):.2f}    | {mean(big, n, 'shifted_IoU'):.3f}"
                  f"            {mean(bow, n, 'shifted_IoU'):.3f}    | {mean(big, n, 'ms'):6.0f} {mean(big, n, 'mean_dose'):.3f}")
    print('\nfresh layouts, mean IoU over 64 random processes: all, drift, gain, scattering | bowties: all')
    for n in names:
        print(f'{n:34}', *(f"{mean('fresh', n, 'IoU ' + g):.3f}" for g in ('all', 'drift only', 'gain only', 'scattering only')),
              '|', f"{mean('fresh bowties', n, 'IoU all'):.3f}")
    n = next(x for x in names if x.startswith('Network + '))
    print('\nIoU per family:', {f: round(float(np.mean([float(r['IoU']) for r in rows if r['family'] == f and r['method'] == n
                                                        and r['split'].startswith('fresh')])), 3) for f in (*FAMILIES, 'bowtie')})
    for t in (0.01, 0.03, 0.05, 0.1):
        print(f"virtual instrument, dwell step {t} us: IoU {mean('fresh', n, f'tick{t}_IoU'):.3f}, bowties "
              f"{mean('fresh bowties', n, f'tick{t}_IoU'):.3f}, {mean('fresh', n, f'tick{t}_us'):.0f} us per field, dose error {mean('fresh', n, f'tick{t}_rmse'):.3f}, "
              f"points skipped {mean('fresh', n, f'tick{t}_skipped'):.0f}, clipped {mean('fresh', n, f'tick{t}_clipped'):.0f}")


if __name__ == '__main__':
    if sys.argv[1] == 'val':
        validate()
    elif sys.argv[1] == 'test':
        test()
    else:
        report(list(csv.DictReader(open(Path(__file__).with_name('results.csv')))))

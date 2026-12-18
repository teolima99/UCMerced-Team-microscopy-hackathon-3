"""Two ways in which the score could be too good: the simulator that trains also tests, with no noise and one grid.
1. Electrons are counted: Poisson number of electrons per beam position, at the dose scale of the kit's virtual instrument.
2. The developed edge is read on a grid twice as fine, against the true outline of the shape."""
from scipy.ndimage import gaussian_filter

from evaluate import *

settings = json.loads(Path(__file__).with_name('settings.json').read_text())
plans = methods(settings)
keep = [n for n in plans if n.startswith('Uniform 4') or n.endswith('our loss') or n == 'Physics 35 (kit)' or n.startswith('Network + ')]
cases = [(f, s) for f in (*FAMILIES, 'bowtie') for s in range(3000, 3020)]
rng = np.random.default_rng(3)


def electrons(threshold_uC_cm2):
    """Electrons on one beam position at normalised dose 1."""
    return threshold_uC_cm2 * 1e-6 / 1.602e-19 * (PITCH * 1e-7) ** 2


def fine(dose, f, s):
    d = np.kron(dose, np.ones((2, 2)))
    g = lambda nm: gaussian_filter(d, nm / (PITCH / 2), mode='constant', truncate=4)
    p = NOMINAL
    e = (1 - p.fraction) * g(p.core) + p.fraction * g(p.halo)
    e = np.roll(e, (2 * p.dy, 2 * p.dx), (0, 1))
    return metrics(e >= 1, geometry(f, s, 2 * SIZE, PITCH / 2), PITCH / 2)['IoU']


scales = (300, 3000, 30000)
print('electrons per position at dose 1:', {t: round(electrons(t), 1) for t in scales})
for n in keep:
    out = []
    for f, s in cases:
        m = geometry(f, s)
        d = np.asarray(plans[n](m), dtype=float)
        row = [score(d, NOMINAL, m)['IoU'], fine(d, f, s)]
        for t in scales:
            k = electrons(t)
            row.append(np.mean([score(rng.poisson(d * k) / k, NOMINAL, m)['IoU'] for _ in range(8)]))
        out.append(row)
    out = np.array(out)
    for label, part in (('held-out', out[:60]), ('bowties', out[60:])):
        print(f'{n:30} {label:9} no noise {part[:,0].mean():.3f} | fine grid {part[:,1].mean():.3f} | counted electrons, '
              + ', '.join(f'{t} uC/cm2: {v:.3f}' for t, v in zip(scales, part[:, 2:].mean(0))), flush=True)

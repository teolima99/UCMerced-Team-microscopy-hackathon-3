"""The differentiable simulator must equal the kit's one, for all presets and drifts."""
from dataclasses import replace
from litho import *
from twinlitho import PRESETS, TwinLitho
rng = np.random.default_rng(0)
worst = 0
for base in PRESETS.values():
    for dx, dy, gain in [(0, 0, 1), (2, -1, 1), (4, 0, .87), (-3, 5, 1.1)]:
        p = replace(base, dx=dx, dy=dy, gain=gain)
        d = rng.uniform(0, 4, (80, 80))
        ours = expose(torch.tensor(d)[None], vector(p).double()[None])[0].numpy()
        worst = max(worst, np.abs(ours - TwinLitho(p).forward(d)).max())
print('largest exposure difference from the kit:', worst)
assert worst < 1e-5

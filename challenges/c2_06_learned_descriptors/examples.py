"""What the images look like (figure of the README): five small simulations, a minute on a CPU. C206_DEVICE=cpu python examples.py -> examples.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from images import region, render
from ising import DEV, PLANES, simulate

CASES = [("disordered\nK1 = 0.10, K2 = 0", (.10, 0)), ("a pair to tell apart: first\nK1 = 0.30, K2 = 0.05", (.30, .05)), ("a pair to tell apart: second\nK1 = 0.34, K2 = 0.05", (.34, .05)),
         ("ordered\nK1 = 0.50, K2 = 0", (.50, 0)), ("alternating\nK1 = -0.45, K2 = 0", (-.45, 0))]
s = simulate(PLANES["j1j2"][1](np.array([k for _, k in CASES])), 3000, 5)
g = torch.Generator(DEV).manual_seed(3)
x = render(region(torch.as_tensor(s, device=DEV), torch.zeros(len(s), 2, dtype=torch.long, device=DEV)), g)[:, 0].cpu().numpy()
fig, ax = plt.subplots(1, len(CASES), figsize=(14, 3.5), layout="constrained")
for a, im, (t, _) in zip(ax, x, CASES):
    a.imshow(im, cmap="gray", vmin=-2.5, vmax=2.5, extent=(0, 30, 30, 0))
    a.set_title(t, fontsize=11)
    a.set_xlabel("atoms")
fig.savefig("examples.png", dpi=100)

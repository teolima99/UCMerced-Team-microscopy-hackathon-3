"""Learn a 32-number descriptor of an image without labels and without telling the network any symmetry.

Contrastive rule (InfoNCE): two different regions of the same sample must have similar descriptors, regions of
other samples different ones. What two separate regions share is the condition of the material.

python train.py NAME SET KIND POSITIVES SEED [steps]
  SET        j1j2_train, j1j2_trainj1 (K2 = 0 only), aniso_train
  KIND       cnn | mlp (no weight sharing: not even translations are built in)
  POSITIVES  sample (two regions of one sample) | condition (two samples made at the same parameters)
             | imposed (as sample, plus random rotation, mirror and spin flip: symmetries given by hand)
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from images import CROP, render, two_regions
from ising import DEV, OUT


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class CNN(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        layers, c = [], 1
        for w, k, s in [(32, 5, 2), (64, 3, 2), (64, 3, 1), (128, 3, 1)]:
            layers += [nn.Conv2d(c, w, k, s), ChannelNorm(w), nn.GELU()]
            c = w
        self.body, self.out = nn.Sequential(*layers), nn.Linear(c, dim)

    def forward(self, x):
        return self.out(self.body(x).mean((2, 3)))


def mlp(dim=32):
    return nn.Sequential(nn.Flatten(), nn.Linear(CROP * CROP, 1024), nn.LayerNorm(1024), nn.GELU(),
                         nn.Linear(1024, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, dim))


def make(kind):
    return CNN() if kind == "cnn" else mlp()


def random_symmetry(s, g):
    """A random element of (rotations and mirrors of the square) x (spin flip) for each configuration."""
    r = torch.randint(0, 2, (3, len(s), 1, 1), device=s.device, generator=g).bool()
    s = torch.where(r[0], s.transpose(1, 2), s)
    s = torch.where(r[1], s.flip(1), s)
    s = torch.where(r[2], s.flip(2), s)
    return s * (torch.randint(0, 2, (len(s), 1, 1), device=s.device, generator=g) * 2 - 1)


def main(name, dataset, kind, positives, seed, steps=6000, batch=512, temp=.1):
    seed, steps, dev = int(seed), int(steps), DEV
    torch.manual_seed(seed)
    g = torch.Generator(dev).manual_seed(seed)
    s = torch.as_tensor(np.load(f"{OUT}/{dataset}.npz")["s"], device=dev)          # parameters, 2 samples, 64, 64
    net = make(kind).to(dev)
    head = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 64)).to(dev)
    par = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(par, 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.05)
    t0, run = time.time(), 0.
    for step in range(steps):
        i = torch.randperm(len(s), device=dev, generator=g)[:batch]
        j = torch.randint(0, 2, (batch,), device=dev, generator=g)
        a, b = two_regions(s[i, j], g)
        if positives == "condition":
            b = two_regions(s[i, 1 - j], g)[0]
        if positives == "imposed":
            a, b = random_symmetry(a, g), random_symmetry(b, g)
        x = render(torch.cat([a, b]), g)
        with torch.autocast(dev, torch.bfloat16):
            z = head(net(x))
        z = F.normalize(z.float(), dim=1)
        sim = z @ z.T / temp
        sim.fill_diagonal_(-1e9)
        target = torch.arange(2 * batch, device=dev).roll(batch)
        loss = F.cross_entropy(sim, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if (step + 1) % 500 == 0 or step + 1 == steps:
            print(f"{name} {step+1} loss {run/500:.3f} (chance {np.log(2*batch-1):.2f}) {time.time()-t0:.0f} s", flush=True)
            run = 0.
    torch.save({"net": net.state_dict(), "kind": kind, "seconds": time.time() - t0}, f"{OUT}/{name}.pt")


if __name__ == "__main__":
    main(*sys.argv[1:])

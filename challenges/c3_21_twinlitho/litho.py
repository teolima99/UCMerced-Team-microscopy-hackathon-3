"""Differentiable copy of the TwinLitho simulator, random training layouts, dose network."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KIT = Path(os.environ.get('TWINLITHO', Path.home() / 'projects/mic_hackathon_3/ext/TwinLitho'))
sys.path.insert(0, str(KIT))

SIZE, PITCH, CAP = 80, 0.5, 4.0
# Process vector: core sigma (nm), halo sigma (nm), halo fraction, gain, drift x, drift y (pixels)
NAMES = ('core', 'halo', 'fraction', 'gain', 'dx', 'dy')
# Half-width of the tolerance box at tolerance 1: relative for the first four, pixels for the drift.
TOLERANCE = torch.tensor([0.25, 0.20, 0.20, 0.20, 2.0, 2.0])


def vector(process):
    """Kit Process -> process vector."""
    return torch.tensor([float(getattr(process, k)) for k in NAMES])


def blur_matrix(sigma_nm, offset):
    """Batch of 1D blur matrices (B, N, N); same truncation and normalisation as the kit."""
    s = (sigma_nm / PITCH)[:, None, None]
    radius = torch.ceil(4 * s)
    i = torch.arange(SIZE, device=s.device, dtype=s.dtype)
    r = i[None, :, None] - i[None, None, :] - offset[:, None, None]
    k = torch.exp(-0.5 * (r / s) ** 2) * (r.abs() <= radius + 1e-4)
    n = torch.arange(-400, 401, device=s.device, dtype=s.dtype)[None, None]
    total = (torch.exp(-0.5 * (n / s) ** 2) * (n.abs() <= radius + 1e-4)).sum(-1, keepdim=True)
    came_from = i[None, :, None] - offset[:, None, None]      # the kit loses what drifts in from outside the field
    return k / total * ((came_from > -0.5) & (came_from < SIZE - 0.5))


def expose(dose, p):
    """Exposure of doses (B, N, N) under process vectors (B, 6)."""
    def spread(sigma):
        return blur_matrix(sigma, p[:, 5]) @ dose @ blur_matrix(sigma, p[:, 4]).transpose(1, 2)
    f = p[:, 2, None, None]
    return p[:, 3, None, None] * ((1 - f) * spread(p[:, 0]) + f * spread(p[:, 1]))


def perturb(p, tolerance, rng=None):
    """Random process near p, uniform in the tolerance box; drift error in whole pixels."""
    u = 2 * torch.rand(p.shape, device=p.device, generator=rng) - 1
    d = u * TOLERANCE.to(p) * tolerance[:, None]
    q = p.clone()
    q[:, :4] = p[:, :4] * (1 + d[:, :4])
    q[:, 4:] = p[:, 4:] + torch.round(d[:, 4:] * 1.25)   # 1.25: gives the extreme pixel equal weight
    return q


def iou_loss(exposure, target, contrast):
    m = torch.sigmoid(contrast * (exposure - 1))
    both = (m * target).sum((1, 2))
    return 1 - both / (m.sum((1, 2)) + target.sum((1, 2)) - both)


def hard_iou(exposure, target):
    m, t = exposure >= 1, target > 0.5
    return (m & t).sum((1, 2)) / (m | t).sum((1, 2)).clamp(min=1)


# ---------------------------------------------------------------- training layouts
def random_layouts(n, device):
    """Gratings, dot and ring arrays, bars, ellipses and blobs at any angle. No triangles, no bowties."""
    def u(a, b):
        return a + (b - a) * torch.rand(n, 1, 1, device=device)
    c = (torch.arange(SIZE, device=device) - (SIZE - 1) / 2) * PITCH
    y0, x0 = torch.meshgrid(c, c, indexing='ij')
    a = u(0, math.pi) * (torch.rand(n, 1, 1, device=device) < 0.5)   # half are axis-aligned
    xs, ys = x0 - u(-4, 4), y0 - u(-4, 4)
    x, y = xs * a.cos() + ys * a.sin(), ys * a.cos() - xs * a.sin()
    w, p = u(1.2, 5), u(5, 13)
    gx, gy = (x - p * torch.round(x / p)).abs(), (y - p * torch.round(y / p)).abs()
    kinds = [gx < w / 2, torch.hypot(gx, gy) < w / 2,
             (torch.hypot(gx, gy) - p * u(0.2, 0.36)).abs() < w / 3]
    bars = torch.zeros(n, SIZE, SIZE, dtype=torch.bool, device=device)
    ovals = bars.clone()
    for _ in range(4):
        cx, cy, l, h = u(-13, 13), u(-13, 13), u(1.5, 14), u(1.3, 6)
        on = torch.rand(n, 1, 1, device=device) < 0.7
        bars |= on & ((x - cx).abs() < l / 2) & ((y - cy).abs() < h / 2)
        ovals |= on & (((x - cx) / l * 2) ** 2 + ((y - cy) / h * 2) ** 2 < 1)
    noise = torch.randn(n, SIZE, SIZE, device=device)
    k = blur_matrix(u(1.2, 3.5)[:, 0, 0], torch.zeros(n, device=device))
    noise = k @ noise @ k.transpose(1, 2)
    noise = noise / noise.std((1, 2), keepdim=True)
    kinds += [bars, ovals, noise > u(0.3, 1.5)]
    pick = torch.randint(len(kinds), (n,), device=device)
    mask = torch.stack(kinds)[pick, torch.arange(n, device=device)]
    mask = (mask & (x0.abs() < 17.5) & (y0.abs() < 17.5)).float()
    mask[mask.sum((1, 2)) < 4, 36:44, 36:44] = 1.0
    return mask


def random_process(n, device):
    """Planning conditions that span the four presets of the kit."""
    lo = torch.tensor([0.5, 10.0, 0.05, 0.85, 0, 0], device=device)
    hi = torch.tensor([1.6, 22.0, 0.26, 1.15, 0, 0], device=device)
    return lo + (hi - lo) * torch.rand(n, 6, device=device)


# ---------------------------------------------------------------- network
class DoseNet(nn.Module):
    """U-Net: target + planning conditions + tolerance -> dose in [0, CAP]."""
    def __init__(self, b=32):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2, self.e3 = block(8, b), block(b, 2 * b), block(2 * b, 4 * b)
        self.mid = block(4 * b, 4 * b)
        self.d3, self.d2, self.d1 = block(8 * b, 2 * b), block(4 * b, b), block(2 * b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, target, p, tolerance):
        # The known drift is compensated exactly afterwards, so the network never sees it.
        still = p.clone()
        still[:, 4:] = 0
        planes = torch.stack([torch.log(p[:, 0]), torch.log(p[:, 1] / 13), p[:, 2] * 4, p[:, 3] - 1,
                              tolerance], 1)[:, :, None, None].expand(-1, -1, SIZE, SIZE)
        seen = expose(target, still)
        core = still.clone()
        core[:, 2] = 0
        x = torch.cat([target[:, None], seen[:, None], expose(target, core)[:, None], planes], 1)
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        h = self.mid(F.max_pool2d(c, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode='nearest')
        h = self.d3(torch.cat([up(h), c], 1))
        h = self.d2(torch.cat([up(h), b], 1))
        h = self.d1(torch.cat([up(h), a], 1))
        dose = CAP * torch.sigmoid(self.out(h)[:, 0] + 3 * target - 2)
        return undrift(dose, p)


def undrift(dose, p):
    """Write the pattern where the known drift (whole pixels) will bring it back on target."""
    if not p[:, 4:].any():
        return dose
    return torch.stack([torch.roll(d, (-int(q[5]), -int(q[4])), (0, 1)) for d, q in zip(dose, p)])


def optimise(target, p, dose, tolerance, steps, rate, contrast=(12, 12), samples=8, seed=0):
    """Adam on the dose itself, on the same loss as the network. tolerance 0: planned process only."""
    rng = torch.Generator(dose.device).manual_seed(seed)
    n = len(target)
    d = dose.clone().clamp(0, CAP).requires_grad_(True)
    adam = torch.optim.Adam([d], lr=rate, betas=(0.8, 0.99))
    m = samples if tolerance > 0 else 1
    tt, pp = target.repeat_interleave(m, 0), p.repeat_interleave(m, 0)
    level = torch.full((n * m,), float(tolerance), device=dose.device)
    for k in range(steps):
        c = contrast[0] + (contrast[1] - contrast[0]) * k / max(1, steps - 1)
        q = perturb(pp, level, rng) if tolerance > 0 else pp
        loss = iou_loss(expose(d.repeat_interleave(m, 0), q), tt, c).sum() / m
        adam.zero_grad()
        loss.backward()
        adam.step()
        with torch.no_grad():
            d.clamp_(0, CAP)
    return d.detach()

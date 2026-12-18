"""Spins -> STM-like images (blobs of the organisers' notebook: bright 1.25, dark 0.70, 4 % jitter), on the GPU."""
import torch
import torch.nn.functional as F

from ising import L

PITCH, ATOMS, CROP = 4, 32, 120     # pixels per atom, atoms per side rendered, pixels per side of the image


USUAL = dict(sigma=(.9, 1.3), slow=(0, .15), noise=(.05, .2))         # ranges used in training: pixels, blob height 1 = 1
HARSH = dict(sigma=(1.4, 1.6), slow=(.15, .3), noise=(.25, .4))       # outside them: blurred, noisier, uneven


def render(spins, g, start=None, setting=USUAL):
    """spins (B, 32, 32) -> standardised images (B, 1, 120, 120), each with its own imaging settings.

    start: (B, 2) pixel position of the crop, 0..8; random when None. g: torch generator (same seed = same settings).
    """
    B, dev = len(spins), spins.device
    u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(B, *s, device=dev, generator=g)
    n = PITCH * ATOMS
    amp = torch.where(spins > 0, 1.25, 0.70) * (1 + .04 * torch.randn(spins.shape, device=dev, generator=g))
    sigma = u(*setting["sigma"], 1, 1)
    # separable Gaussian blobs at the centres of 4 x 4 pixel cells
    x = torch.arange(n, device=dev) + .5
    c = (torch.arange(ATOMS, device=dev) + .5) * PITCH
    G = torch.exp(-(x[None, :, None] - c[None, None]) ** 2 / (2 * sigma ** 2))      # B, pixels, atoms
    img = G @ amp @ G.transpose(1, 2)
    # slow background: a plane wave with less than about one period in the image
    k = u(-1.2, 1.2, 2, 1, 1) * 2 * torch.pi / n
    img = img + u(*setting["slow"], 1, 1) * torch.sin(k[:, 0] * x[None, :, None] + k[:, 1] * x[None, None] + u(0, 6.283, 1, 1))
    img = img + u(*setting["noise"], 1, 1) * torch.randn(img.shape, device=dev, generator=g)
    if start is None:
        start = torch.randint(0, 9, (B, 2), device=dev, generator=g)
    r = torch.arange(CROP, device=dev)
    b = torch.arange(B, device=dev)[:, None, None]
    img = img[b, (start[:, :1] + r)[:, :, None], (start[:, 1:] + r)[:, None, :]]
    return standardise(img)[:, None]


def standardise(img):
    return (img - img.mean((-2, -1), keepdim=True)) / img.std((-2, -1), keepdim=True)


def two_regions(s, g):
    """Two disjoint 32 x 32 regions of each periodic 64 x 64 configuration, side by side or one above the other."""
    B, dev = len(s), s.device
    o = torch.randint(0, L, (B, 2), device=dev, generator=g)
    side = torch.randint(0, 2, (B,), device=dev, generator=g)
    far = torch.stack([side, 1 - side], 1) * (L // 2)
    return region(s, o), region(s, o + far)


def region(s, o):
    r = torch.arange(ATOMS, device=s.device)
    b = torch.arange(len(s), device=s.device)[:, None, None]
    return s[b, ((o[:, :1] + r) % L)[:, :, None], ((o[:, 1:] + r) % L)[:, None, :]]

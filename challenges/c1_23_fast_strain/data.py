"""Image pairs with exactly known displacement, made on the GPU.

A pair is rendered from a texture, a continuous function tex(p): real SEM microstructure or speckle.
    reference image  I0(x) = tex(x)
    loaded image     I1(y) = tex(x)  with  y = x + u(x)
u is an analytic field (affine + waves, optionally an opening crack), and y -> x is solved by fixed point, so
the truth does not depend on image interpolation. Blur, brightness and noise are then added to each image independently.
"""
import math, os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DATA = os.environ.get('C123_DATA', 'AI_DIC')
REAL = {'1000x': ('Referenz oben.tif', 'Test 1634N oben.tif'), '2500x': ('Referenz 2500 oben.bmp', 'Test 78k oben2500.bmp')}


def load(name):
    """Grey image as float32. The tif files are palette images whose index is the grey value."""
    a = np.array(Image.open(os.path.join(DATA, name)))
    a = a[..., 0] if a.ndim == 3 else a
    return (a[:2190] if name.endswith('tif') else a).astype(np.float32)   # cut the Zeiss banner


def real_textures(split):
    """train/dev: the 1000x reference image, without the field of view of the 2500x images. test: the 2500x reference image.

    The blur removes the recorded noise: otherwise it would move with the specimen and be a perfect, unreal, marker.
    """
    if split == 'test':
        return [cv2.GaussianBlur(load(REAL['2500x'][0]), (0, 0), 1.5)]
    a = cv2.GaussianBlur(load(REAL['1000x'][0]), (0, 0), 1.0)
    if split == 'dev':
        return [a[1740:]]
    return [a[:1700, :890], a[:1700, 2200:], a[:660, 890:2200]]


def speckle_noise(n, dot, rng):
    """Training speckle: thresholded smooth noise, dots of about `dot` pixels."""
    g = cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), dot / 2.5)
    g = (g / g.std() - rng.uniform(-0.5, 1.0)) * rng.uniform(1, 6)
    return 255 / (1 + np.exp(-g))


def speckle_disks(n, dot, rng, cover=0.5):
    """Test speckle, a kind never used in training: random overlapping disks of varying size."""
    k = 4                                                                  # fractional bits, anti-aliased edges
    a = np.full((n, n), 210, np.uint8)
    for _ in range(int(-math.log(1 - cover) * n * n / (math.pi * dot ** 2 / 4))):
        r = max(0.8, rng.normal(dot / 2, dot / 8))
        c = (rng.uniform(0, n, 2) * 2 ** k).astype(int)
        cv2.circle(a, (int(c[0]), int(c[1])), int(r * 2 ** k), 40, -1, cv2.LINE_AA, k)
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.8)


class Field:
    """Displacement u(x) in pixels for a batch; x has shape (B, N, 2) in (x, y) order, origin in the image centre."""

    def __init__(self, B, size, shift, strain, crack, gen, dev):
        r = lambda *s: torch.rand(*s, generator=gen, device=dev)
        self.shift = (2 * r(B, 1, 2) - 1) * shift
        amp = strain * r(B, 1, 1)
        self.A = (2 * r(B, 2, 2) - 1) * amp
        K = 10
        lam = torch.exp(math.log(100) + r(B, 1, K) * math.log(max(size) * 2 / 100))
        th = 2 * math.pi * r(B, 1, K)
        self.k = 2 * math.pi / lam[:, 0, :, None] * torch.stack([th.cos(), th.sin()], -1)[:, 0]        # B,K,2
        self.ph = 2 * math.pi * r(B, 1, K)
        self.w = (2 * r(B, K, 2) - 1) * amp * lam[:, 0, :, None] / (2 * math.pi) / K ** 0.5 * 1.5
        S = max(size)
        a = 2 * math.pi * r(B, 1)
        self.t = torch.stack([a.cos(), a.sin()], -1)                                                  # crack direction
        self.n = torch.stack([-a.sin(), a.cos()], -1)
        self.tip = (r(B, 1, 2) - 0.5) * 0.6 * S
        on = (r(B, 1) < crack).float()
        self.open = on * (0.05 + 0.6 * r(B, 1))                                                       # px per sqrt(px)
        self.pre = on * (r(B, 1) < 0.5) * 0.2 * r(B, 1)                                               # already open in I0
        self.L = S * (0.2 + 0.5 * r(B, 1))

    def local(self, x):
        q = x - self.tip
        s = (q * self.t).sum(-1).clamp(min=0)
        return s / torch.sqrt(s + 20), (q * self.n).sum(-1)               # opening profile, signed distance to the crack

    def side(self, x, sgn):
        """Displacement of the material on side sgn (+1/-1) of the crack, continued smoothly across it."""
        u = self.shift + x @ self.A.transpose(1, 2) + torch.sin(x @ self.k.transpose(1, 2) + self.ph) @ self.w
        s, d = self.local(x)
        return u + (sgn * 0.5 * self.open * s * torch.exp(-d.abs() / self.L))[..., None] * self.n

    def __call__(self, x):
        s, d = self.local(x)
        return torch.where((d >= 0)[..., None], self.side(x, 1.), self.side(x, -1.)), d.abs() >= 0.5 * self.pre * s

    def inverse(self, y, it=8):
        """Material point x seen at y, and whether there is one (False inside the open crack)."""
        out, ok = y.clone(), torch.zeros(y.shape[:2], dtype=torch.bool, device=y.device)
        for sgn in (1., -1.):
            x = y
            for _ in range(it):
                x = y - self.side(x, sgn)
            s, d = self.local(x)
            good = (sgn * d >= 0.5 * self.pre * s) & ((sgn > 0) | (d < 0)) & ~ok
            out = torch.where(good[..., None], x, out)
            ok = ok | good
        return out, ok


def grid(h, w, dev):
    y, x = torch.meshgrid(torch.arange(h, device=dev) - (h - 1) / 2, torch.arange(w, device=dev) - (w - 1) / 2, indexing='ij')
    return torch.stack([x, y], -1).float().reshape(1, -1, 2)


def blur(im, sig):
    r = torch.arange(-4, 5, device=im.device).float()
    k = torch.exp(-r ** 2 / (2 * sig.clamp(min=0.05)[:, None] ** 2))
    k = k / k.sum(1, keepdim=True)
    B = im.shape[0]
    x = F.conv2d(F.pad(im.transpose(0, 1), (4, 4, 4, 4), mode='replicate'), k.view(B, 1, 1, 9), groups=B)
    return F.conv2d(x, k.view(B, 1, 9, 1), groups=B).transpose(0, 1)


def render(tex, size, gen, zoom, shift, strain, crack, noise, jitter=True):
    """One pair per texture in the list. Returns I0, I1 (B,1,H,W; 0-255), truth (B,2,H,W), mask (B,1,H,W)."""
    dev, (h, w), B = tex[0].device, size, len(tex)
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)
    f, g = Field(B, size, shift, strain, crack, gen, dev), grid(h, w, dev).expand(B, -1, -1)
    u, solid = f(g)
    back, seen = f.inverse(g)
    z, a = zoom[0] * (zoom[1] / zoom[0]) ** r(B), 2 * math.pi * r(B) * jitter
    R = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], -1).view(B, 2, 2) / z[:, None, None]
    out = []
    centre = [(r(2) - 0.5) * torch.tensor([t.shape[1], t.shape[0]], device=dev) * 0.8 for t in tex]
    for p, ok in ((g, solid), (back, seen)):
        im = []
        for b, t in enumerate(tex):
            q = (p[b] @ R[b].T + centre[b]) * 2 / torch.tensor([t.shape[1], t.shape[0]], device=dev)
            im.append(F.grid_sample(t[None, None], q.view(1, h, w, 2), mode='bicubic', padding_mode='reflection', align_corners=False)[0])
        im = torch.where(ok.view(B, 1, h, w), torch.stack(im), torch.full((), 15., device=dev))
        im = blur(im, 0.3 + 0.7 * r(B))
        low = F.interpolate(r(B, 1, 3, 4) - 0.5, (h, w), mode='bicubic', align_corners=True)
        im = (im - 120) * (0.75 + 0.5 * r(B, 1, 1, 1)) + 120 + 30 * (r(B, 1, 1, 1) - 0.5) + 20 * low
        sd = noise[0] + (noise[1] - noise[0]) * r(B, 1, 1, 1)
        im = im + sd * torch.randn(im.shape, generator=gen, device=dev)
        out.append(im.round().clamp(0, 255))
    e = g + u
    inside = (e[..., 0].abs() < w / 2 - 1) & (e[..., 1].abs() < h / 2 - 1)
    return out[0], out[1], u.transpose(1, 2).reshape(B, 2, h, w), (inside & solid).view(B, 1, h, w)

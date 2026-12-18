"""Shared code for challenge 1.2: data loading, split by recording session, mask bank, U-Net, helpers."""
import os, re, sys, glob, collections
import numpy as np
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F

W = os.environ.get("W", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))       # repository root
DATA = os.environ.get("DATA", f"{W}/data/1.2/Images")
KIT = f"{W}/ext/2026_ML_for_Microscopy"
OUT = os.environ.get("OUT", f"{W}/outputs/1.2")
_k = glob.glob(f"{KIT}/1. Data Analysis*/1.2_*/starter_kit")
sys.path.insert(0, os.environ.get("KITDIR") or (_k[0] if _k else "."))


def norm01(a):
    """Per-image robust min-max to [0,1] (1st-99.5th percentile, clipped): heights have arbitrary offset and scale."""
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)


def list_series():
    """Returns dict series_name -> sorted list of (frame_key, path). Series are recording sessions:
    SICM time series = one calendar day (names carry date, time and frame number);
    other single-channel files form their own series by file-name pattern. RGB renderings are skipped."""
    ser = collections.defaultdict(list)
    for f in sorted(os.listdir(DATA)):
        if not f.lower().endswith((".png", ".tif", ".tiff")):
            continue
        p = os.path.join(DATA, f)
        m = re.match(r"(\d{4}-\d\d-\d\d)_(\d\d-\d\d-\d\d)__(\d+)", f)
        if m:
            ser["sicm_" + m.group(1)].append((m.group(2), p))
        else:
            ser["other_" + re.sub(r"\d+", "N", f)].append((f, p))
    return ser


def load_series():
    """Loads every single-channel image into float32 [0,1]. Returns dict series -> (list of names, list of arrays)."""
    out = {}
    for k, v in list_series().items():
        names, arrs = [], []
        for key, p in v:
            im = Image.open(p)
            a = np.array(im)
            if a.ndim == 3:                       # grey images saved as RGB: keep one channel if all three are equal
                if not (a[..., 0] == a[..., 1]).all():
                    continue
                a = a[..., 0]
            names.append(os.path.basename(p)); arrs.append(norm01(a))
        if names:
            out[k] = (names, arrs)
    return out


# ---------------------------------------------------------------- mask bank (kit's own scar.py)
def mask_specs_random(rng):
    """Random damage types and amounts: the kit's mask types that apply to scan data."""
    t = rng.choice(["random_rows", "regular_rows", "pixel_runs", "lakes", "blobs", "cut", "lines", "random_cols", "fibonacci", "mix"],
                   p=[.28, .14, .14, .10, .06, .04, .06, .04, .04, .10])
    if t == "random_rows": return [("random_rows", dict(fraction=float(rng.uniform(.05, .85))))]
    if t == "regular_rows": return [("regular_rows", dict(interval=int(rng.integers(2, 9)), offset=int(rng.integers(0, 8)), keep_every=bool(rng.random() < .5)))]
    if t == "pixel_runs": return [("pixel_runs", dict(fraction_lines=float(rng.uniform(.2, 1)), length_range=(int(rng.integers(4, 12)), int(rng.integers(12, 40))), gap_range=(int(rng.integers(8, 30)), int(rng.integers(30, 90)))))]
    if t == "lakes": return [("lakes", dict(n_lakes=int(rng.integers(1, 12))))]
    if t == "blobs": return [("blobs", dict(n_blobs=int(rng.integers(30, 400))))]
    if t == "cut": return [("cut", dict(frac=float(rng.uniform(.1, .6)), side=str(rng.choice(["below", "above"]))))]
    if t == "lines": return [("lines", dict(n_lines=int(rng.integers(10, 80)), thickness=int(rng.integers(1, 5)), orientation="horizontal"))]
    if t == "random_cols": return [("random_cols", dict(fraction=float(rng.uniform(.05, .5))))]
    if t == "fibonacci": return [("fibonacci", dict(random_offset=True))]
    return [("random_rows", dict(fraction=float(rng.uniform(.05, .5)))), ("lakes", dict(n_lakes=int(rng.integers(1, 5))))]


def build_mask_bank(n, shape=(128, 128), seed=0):
    import scar
    rng = np.random.default_rng(seed)
    bank = []
    while len(bank) < n:
        try:
            m = scar.make_mask(shape, mask_specs_random(rng), seed=int(rng.integers(2**31)))
        except Exception:
            continue
        c = m.mean()
        if 0.02 < c < 0.92:
            bank.append(m)
    return np.stack(bank)


# ---------------------------------------------------------------- model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())


class UNet(nn.Module):
    """Input channels: masked image (0 where missing), mask (1 = measured), previous frame (0 if absent), has_prev plane.
    Output: mean and log-scale (Laplace) of the clean image. Measured pixels are copied back exactly by `forward`."""
    def __init__(self, c=32, depth=4, in_ch=4):
        super().__init__()
        ch = [c * 2 ** min(i, 3) for i in range(depth + 1)]
        self.inp = block(in_ch, ch[0])
        self.down = nn.ModuleList([block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 2, 1)

    def forward(self, x, mask, prev=None, has=None):
        """x: (B,1,H,W) image with arbitrary values where mask==0; mask: 1 = measured; prev: (B,1,H,W) or None;
        has: (B,1,1,1) 1 if the previous frame is given (default: 1 if prev is not None)."""
        H, W_ = x.shape[-2:]
        ph, pw = (-H) % 16, (-W_) % 16
        if prev is None:
            p, hs = torch.zeros_like(x), torch.zeros_like(x)
        else:
            hs = (torch.ones_like(x) if has is None else has.expand_as(x))
            p = prev * hs
        has = hs
        z = torch.cat([x * mask, mask, p, has], 1)
        z = F.pad(z, (0, pw, 0, ph), mode="reflect") if (ph or pw) else z
        s = [self.inp(z)]
        for d in self.down:
            s.append(d(F.avg_pool2d(s[-1], 2)))
        h = s.pop()
        for u in self.up:
            h = u(torch.cat([F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False), s.pop()], 1))
        o = self.head(h)[..., :H, :W_]
        mu = o[:, :1]
        mu = torch.where(mask > 0, x, mu)                       # measured pixels kept exactly
        logb = o[:, 1:2].clamp(-7, 2)                           # Laplace log scale
        return mu, logb


def laplace_nll(mu, logb, y, miss):
    b = logb.exp()
    l = (y - mu).abs() / b + logb
    return (l * miss).sum() / miss.sum().clamp(min=1)


@torch.no_grad()
def predict(model, x, mask, prev=None, dev="cuda", tta=True):
    """x,mask,prev: numpy (H,W). Returns mean, laplace scale (numpy). Flip test-time augmentation for rows/cols."""
    model.eval()
    xt = torch.from_numpy(x)[None, None].to(dev); mt = torch.from_numpy(mask.astype(np.float32))[None, None].to(dev)
    pt = None if prev is None else torch.from_numpy(prev)[None, None].to(dev)
    outs = []
    for fl in ([[], [3]] if tta else [[]]):
        f = lambda t: t if t is None or not fl else torch.flip(t, fl)
        mu, lb = model(f(xt), f(mt), f(pt))
        outs.append((f(mu), f(lb.exp())))
    mu = torch.stack([o[0] for o in outs]).mean(0)
    b = torch.stack([o[1] for o in outs]).mean(0)
    return mu[0, 0].cpu().numpy(), b[0, 0].cpu().numpy()

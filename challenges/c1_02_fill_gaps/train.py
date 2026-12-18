"""Train the probabilistic inpainting U-Net. Everything lives on the GPU (images, mask bank, augmentation).
usage: python train.py MINUTES SEED [WIDTH]
Split by recording session (see splits.py); the test sessions are never read here."""
import sys, time, json, math
import numpy as np, torch
from common import *
from splits import split_series, frames_of

minutes, seed = float(sys.argv[1]), int(sys.argv[2])
width = int(sys.argv[3]) if len(sys.argv) > 3 else 32
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(seed); np.random.seed(seed)
os.makedirs(OUT, exist_ok=True)

ser = load_series()
sp = split_series(ser)
print({k: [(s, len(ser[s][0])) for s in v] for k, v in sp.items()}, flush=True)

CROP = 128


def to_gpu(keys):
    """list of (tensor HxW, prev tensor or None) on the device"""
    items = []
    for s in keys:
        names, arrs = ser[s]
        fr = frames_of(names)
        for i, a in enumerate(arrs):
            pv = None
            if fr[i] is not None and i > 0 and fr[i - 1] is not None and 0 < fr[i] - fr[i - 1] <= 2 and arrs[i - 1].shape == a.shape:
                pv = arrs[i - 1]
            items.append((torch.from_numpy(a).to(dev), None if pv is None else torch.from_numpy(pv).to(dev)))
    return items


train_items, val_items = to_gpu(sp["train"]), to_gpu(sp["val"])
print("train images", len(train_items), "with previous frame", sum(p is not None for _, p in train_items), "val", len(val_items), flush=True)
bank = torch.from_numpy(build_mask_bank(6000, (CROP, CROP), seed=seed)).to(dev)       # True = missing
vbank = torch.from_numpy(build_mask_bank(400, (CROP, CROP), seed=1000 + seed)).to(dev)
print("mask bank", bank.shape, "mean missing %.2f" % bank.float().mean().item(), flush=True)


def batch(items, B, bnk, rng, aug=True):
    xs, ps, hs, ms = [], [], [], []
    for _ in range(B):
        x, p = items[rng.integers(len(items))]
        H, W_ = x.shape
        i, j = rng.integers(0, H - CROP + 1), rng.integers(0, W_ - CROP + 1)
        c = x[i:i + CROP, j:j + CROP]
        pc = c if p is None else p[i:i + CROP, j:j + CROP]
        m = bnk[rng.integers(len(bnk))]
        if aug:
            if rng.random() < .5: c, pc = c.flip(0), pc.flip(0)
            if rng.random() < .5: c, pc = c.flip(1), pc.flip(1)
            if rng.random() < .5: m = m.flip(0)
            if rng.random() < .5: m = m.flip(1)
            a, b = rng.uniform(.6, 1.4), rng.uniform(-.15, .15)           # height rescaling and offset
            c, pc = ((c - .5) * a + .5 + b).clamp(0, 1), ((pc - .5) * a + .5 + b).clamp(0, 1)
        xs.append(c); ps.append(pc); ms.append(m)
        hs.append(float(p is not None and rng.random() < .7))               # previous frame also dropped at random
    x = torch.stack(xs)[:, None]; p = torch.stack(ps)[:, None]; m = (~torch.stack(ms))[:, None].float()
    return x, m, p, torch.tensor(hs, device=dev)[:, None, None, None]


model = UNet(width).to(dev).to(memory_format=torch.channels_last)
print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
B = 96
rng = np.random.default_rng(seed)
vr = np.random.default_rng(123)
vb = [batch(val_items, 64, vbank, vr, aug=False) for _ in range(6)]       # fixed validation batches


def val():
    model.eval(); tot, mae = 0, 0
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        for x, m, p, h in vb:
            mu, lb = model(x, m, p, h); miss = 1 - m
            tot += laplace_nll(mu.float(), lb.float(), x, miss).item(); mae += ((mu.float() - x).abs() * miss).sum().item() / miss.sum().item()
    model.train(); return tot / len(vb), mae / len(vb)


t0, step, best = time.time(), 0, 1e9
T = minutes * 60
while True:
    el = time.time() - t0
    if el > T: break
    lr = 2e-3 * (0.5 * (1 + math.cos(math.pi * el / T))) * min(1, step / 200 + .01) + 1e-5
    for g in opt.param_groups: g["lr"] = lr
    x, m, p, h = batch(train_items, B, bank, rng)
    with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        mu, lb = model(x, m, p, h)
    loss = laplace_nll(mu.float(), lb.float(), x, 1 - m)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    step += 1
    if step % 250 == 0:
        v = val()
        print(f"step {step} t {el:.0f}s lr {lr:.5f} train_nll {loss.item():.4f} val_nll {v[0]:.4f} val_mae_missing {v[1]:.4f}", flush=True)
        if v[0] < best:
            best = v[0]; torch.save(dict(sd=model.state_dict(), width=width), f"{OUT}/model_s{seed}.pt")
v = val(); print("final", step, v, flush=True)
if v[0] < best:
    torch.save(dict(sd=model.state_dict(), width=width), f"{OUT}/model_s{seed}.pt")
print("saved best val nll", min(best, v[0]), flush=True)

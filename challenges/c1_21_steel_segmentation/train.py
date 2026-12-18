"""Train and validate the configurations of experiments.py: python train.py NAME:SEED [NAME:SEED ...]. Never reads the test images."""
import json, sys, time
import numpy as np, torch
import torch.nn.functional as F
from data import HERE, load, split
from experiments import CONFIGS
from metrics import image_row, summary
from nets import build

OUT = HERE.parents[1] / "outputs" / "c1_21"
dev = "cuda" if torch.cuda.is_available() else "cpu"


def tensors(ids):
    pairs = [load(i) for i in ids]
    x = torch.tensor(np.stack([p[0] for p in pairs]), device=dev).float()[:, None]
    y = torch.tensor(np.stack([p[1] for p in pairs]), device=dev).long()
    return (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True), y


def augment(x, y, how, g):
    k = int(torch.randint(4, (1,), generator=g))
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2))
    if torch.rand(1, generator=g) < 0.5:
        x, y = x.flip(3), y.flip(2)
    if "geometry" in how:  # rotation by any angle, zoom 0.7-1.4
        n = len(x)
        a, s = torch.rand(n, generator=g) * 2 * np.pi, torch.exp((torch.rand(n, generator=g) * 2 - 1) * 0.35)
        th = torch.stack([torch.stack([s * a.cos(), -s * a.sin(), 0 * a], 1), torch.stack([s * a.sin(), s * a.cos(), 0 * a], 1)], 1)
        grid = F.affine_grid(th.to(dev), x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
        y = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="reflection", align_corners=False)[:, 0].long()
    if "contrast" in how:  # gain, offset, slow shading, blur, noise
        r = lambda lo, hi: (torch.rand(len(x), 1, 1, 1, generator=g) * (hi - lo) + lo).to(dev)
        x = x * r(0.7, 1.4) + r(-0.4, 0.4)
        shade = F.interpolate(torch.randn(len(x), 1, 3, 3, generator=g).to(dev), size=x.shape[2:], mode="bicubic")
        x = x + shade * r(0, 0.3)
        if torch.rand(1, generator=g) < 0.3:
            x = F.avg_pool2d(x, 3, 1, 1)
        x = x + torch.randn_like(x) * r(0, 0.25)
    return x, y


def loss_fn(z, y, how):
    ok = y != 255
    ce = F.cross_entropy(z, y, ignore_index=255, reduction="none")
    loss = ce[ok].mean()
    if "dice" in how:
        p, t = z.softmax(1)[:, 1] * ok, (y == 1).float()
        loss = loss + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return loss


@torch.no_grad()
def predict(net, x, tta=False):
    """Probability of martensite; with tta the mean over the 8 flips and quarter turns."""
    net.eval()
    out = torch.zeros(len(x), *x.shape[2:], device=dev)
    ways = [(k, f) for k in range(4) for f in (0, 1)] if tta else [(0, 0)]
    for i in range(0, len(x), 8):
        for k, f in ways:
            b = torch.rot90(x[i:i + 8], k, (2, 3))
            b = b.flip(3) if f else b
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                p = net(b).float().softmax(1)[:, 1]
            p = p.flip(2) if f else p
            out[i:i + 8] += torch.rot90(p, -k, (1, 2)) / len(ways)
    return out


def train(cfg, seed, x, y):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = build(cfg).to(dev)
    new = [p for n, p in net.named_parameters() if not n.startswith("encoder")]
    old = [p for n, p in net.named_parameters() if n.startswith("encoder")]
    groups = [dict(params=new, lr=cfg["lr"])] + ([dict(params=old, lr=cfg["lr"] * cfg.get("encoder_lr", 1))] if old else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    bs = cfg.get("batch", 8)
    steps = cfg["epochs"] * (len(x) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [q["lr"] for q in groups], total_steps=steps, pct_start=0.1)
    curve, net_avg = [], torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.99), use_buffers=True) if cfg.get("ema") else None
    for epoch in range(cfg["epochs"]):
        net.train()
        order, total = torch.randperm(len(x), generator=g), 0.0
        for b in range(len(x) // bs):
            j = order[b * bs:(b + 1) * bs].to(dev)
            bx, by = augment(x[j], y[j], cfg["augment"], g)
            with torch.autocast("cuda", torch.bfloat16):
                z = net(bx)
            loss = loss_fn(z.float(), by, cfg["loss"])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            if net_avg is not None:
                net_avg.update_parameters(net)
            total += loss.item()
        curve.append(total / (len(x) // bs))
    return (net_avg.module if net_avg is not None else net), curve


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[1:]:
        name, seed = job.split(":")
        cfg = CONFIGS[name]
        xt, yt = tensors(split("train" + cfg.get("split", "")))
        xv, yv = tensors(split("val" + cfg.get("split", "")))
        gv = yv.cpu().numpy().astype(np.uint8)
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        net, curve = train(cfg, int(seed), xt, yt)
        torch.cuda.synchronize()
        sec = time.time() - t
        p = predict(net, xv, cfg.get("tta", False)).cpu().numpy()
        score = lambda q: summary([image_row((a > 0.5).astype(np.uint8), b) for a, b in zip(q, gv)])
        res = dict(name=name, seed=int(seed), train_seconds=round(sec, 1), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   parameters=sum(q.numel() for q in net.parameters()), loss_curve=[round(c, 4) for c in curve[::10] + curve[-1:]], val=score(p))
        if cfg.get("tta"):
            res["val_no_tta_mIoU"] = round(float(score(predict(net, xv).cpu().numpy())["mIoU"]), 4)
        np.save(OUT / f"val_{name}_{seed}.npy", p.astype(np.float16))
        torch.save(net.state_dict(), OUT / f"{name}_{seed}.pt")
        res["val"] = {k: round(float(v), 4) for k, v in res["val"].items()}
        print("RUN " + json.dumps(res), flush=True)  # collected into runs.jsonl by collect.py

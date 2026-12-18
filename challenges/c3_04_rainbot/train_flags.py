"""Train the small network that names spoiled wells (needs PyTorch).

    python train_flags.py [WORKERS]

Training spoils are painted by plant() below: our own shapes, broader than the organisers' generator and with a hand.
Test: the organisers' own generator (scoring.add_anomalies) on photos of a colour that was left out, and the one real photo with a hand,
never used for training. Writes results/flags.json, results/flags_left_out.npz (the three networks that each never saw one colour, for evaluate_filter.py)
and, trained on all colours, submission/params.npz.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import HERE, PHOTOS, WELLS, our_filter, photo, scoring

F = our_filter()


def plant(image, centres, r, rng, rate=0.12):
    img, hit, covered = Image.fromarray(image).convert("RGBA"), np.zeros(24, bool), np.zeros(image.shape[:2], bool)
    for x, y in centres:
        if rng.random() > rate:
            continue
        kind = rng.integers(5)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        cx, cy = x + rng.uniform(-0.4, 0.4) * r, y + rng.uniform(-0.4, 0.4) * r
        a, b = rng.uniform(0.35, 1.0, 2) * r
        if kind == 0:  # glare
            d.ellipse([cx - a, cy - b, cx + a, cy + b], fill=(*[int(v) for v in rng.integers(225, 256, 3)], int(rng.integers(150, 256))))
        elif kind == 1:  # shadow
            s = rng.uniform(1.0, 2.2)
            d.ellipse([cx - s * a - r / 3, cy - s * b - r / 3, cx + s * a + r / 3, cy + s * b + r / 3], fill=(*[int(v) for v in rng.integers(0, 50, 3)], int(rng.integers(90, 200))))
        elif kind == 2:  # dirt, bubble skin, dried paint
            d.ellipse([cx - a, cy - b, cx + a, cy + b], fill=(*[int(v) for v in rng.integers(60, 190, 3)], int(rng.integers(130, 240))))
        elif kind == 3:  # writing
            c, n, t = (*[int(v) for v in rng.integers(0, 256, 3)], int(rng.integers(180, 256))), int(rng.integers(3, 7)), rng.uniform(0.2, 0.5) * r
            for k in range(n):
                q = x - r + 2 * r * k / n
                d.rectangle([q, cy - t / 2, q + 2 * r / n * rng.uniform(0.4, 0.8), cy + t / 2], fill=c)
        else:  # pipette tip or tool
            g, s = int(rng.integers(120, 240)), rng.uniform(0.35, 0.8) * r
            d.ellipse([cx - s, cy - s, cx + s, cy + s], fill=(g, g, int(g * rng.uniform(0.85, 1)), 255))
            d.ellipse([cx - s / 3, cy - s / 3, cx + s / 3, cy + s / 3], fill=(g // 3, g // 3, g // 3, 255))
        layer = layer.filter(ImageFilter.GaussianBlur(rng.uniform(0, 6)))
        covered |= np.asarray(layer)[..., 3] > 50
        img = Image.alpha_composite(img, layer)
    if rng.random() < 0.08:  # a hand or an arm from one side
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        x0, w = rng.uniform(0, 1280), rng.uniform(120, 600)
        tone = np.array([200, 150, 130]) * rng.uniform(0.3, 1.15)
        d.polygon([(x0, -50), (x0 + w, -50), (x0 + w * 0.8 + rng.uniform(-400, 400), rng.uniform(300, 900)), (x0 + rng.uniform(-400, 400), rng.uniform(300, 900))],
                  fill=(*[int(v) for v in np.clip(tone, 0, 255)], 255))
        layer = layer.filter(ImageFilter.GaussianBlur(rng.uniform(3, 15)))
        covered |= np.asarray(layer)[..., 3] > 50
        img = Image.alpha_composite(img, layer)
    for k, (x, y) in enumerate(centres):
        b, dist = F.patch(covered, x, y, r)
        hit[k] = b[dist <= r].mean() > 0.12 if b.size else False
    return np.asarray(img.convert("RGB")), hit


def job(a):
    n, seed, kind = a
    p, r = PHOTOS[n], PHOTOS[n]["radius"]
    rng, centres = np.random.default_rng([seed, n, kind == "test"]), [p["wells"][w] for w in WELLS]
    image = photo(p)
    if kind != "real":
        image = scoring.new_light(image, rng)
    if kind == "train":
        image, hit = plant(image, centres, r, rng)
    elif kind == "test":
        image, names = scoring.add_anomalies(image, {w: tuple(p["wells"][w]) for w in WELLS}, r, rng)
        hit = np.array([w in names or w in p["anomalies"] for w in WELLS])
    else:
        hit = np.array([w in p["anomalies"] for w in WELLS])
    return F.features(image, centres, r), hit, p["set"].split("_")[1], bool(p["anomalies"])


def fit(x, y, seed=0):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    x = F.compare(x)
    mean, sd = x.mean(0), x.std(0) + 1e-6
    X, Y = torch.tensor((x - mean) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)[:, None]
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    steps = 6000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(len(X), (1024,))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[i] + 0.3 * torch.randn(1024, X.shape[1])), Y[i])  # blurred inputs: other plates differ
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    out = {"mean": mean, "sd": sd, "layers": 3, "cut": 0.0}
    for k, m in enumerate([net[0], net[2], net[4]]):
        out[f"w{k}"], out[f"b{k}"] = m.weight.detach().numpy().T.astype(float), m.bias.detach().numpy().astype(float)
    return out


def f1(par, x, y):
    F.PAR = par
    s = F.spoiled(x)
    tp = int((s & y).sum())
    return dict(f1=round(float(2 * tp / max(1, s.sum() + y.sum())), 3), found=tp, spoiled=int(y.sum()), false_alarms=int((s & ~y).sum()), wells=len(y))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    N = range(len(PHOTOS))
    cache = os.path.join(HERE, "..", "..", "outputs", "c3_04", "flag_features.npz")  # delete it to paint and measure the photos again
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        good, every = [n for n in N if not PHOTOS[n]["anomalies"]], list(N)
        with Pool(workers) as pool:
            sets = {"train": pool.map(job, [(n, s, "train") for s in range(6) for n in good], chunksize=8),
                    "test": pool.map(job, [(n, 100, "test") for n in good], chunksize=8), "real": pool.map(job, [(n, 0, "real") for n in every], chunksize=8)}
        np.savez_compressed(cache, **{f"{k}_{i}": np.concatenate([r[i] for r in v]) if i < 2 else np.repeat([r[i] for r in v], 24) for k, v in sets.items() for i in range(4)})
    z = np.load(cache)
    data = {k: [z[f"{k}_{i}"] for i in range(4)] for k in ("train", "test", "real")}
    report, blind = {}, {}
    for colour in ("green", "orange", "blue"):
        x, y, c, _ = data["train"]
        par = fit(x[c != colour], y[c != colour])
        blind.update({f"{colour}/{k}": v for k, v in par.items()})
        x, y, c, h = data["test"]
        report[f"{colour} left out, organisers' spoils"] = f1(par, x[c == colour], y[c == colour])
        x, y, c, h = data["real"]
        report[f"{colour} left out, photos as they are"] = f1(par, x[(c == colour) & ~h], y[(c == colour) & ~h])
        if colour == "blue":
            report["blue left out, the real photo with a hand"] = f1(par, x[h], y[h])
    for k, v in report.items():
        print(k, v)
    json.dump(report, open(os.path.join(HERE, "results", "flags.json"), "w"), indent=1)
    np.savez(os.path.join(HERE, "results", "flags_left_out.npz"), **blind)
    path = os.path.join(HERE, "submission", "params.npz")
    old = {k: v for k, v in np.load(path).items() if k in ("b", "pattern")}
    np.savez(path, **old, **fit(*data["train"][:2]))

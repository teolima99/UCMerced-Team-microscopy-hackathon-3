"""python train.py OUT MINUTES  -  trains on scans made on the fly; checks on the organisers' 150 training scans, never trained on."""
import json, math, os, sys, threading, time
import multiprocessing as mp
import numpy as np
import torch
from torch.nn import functional as F
from gen import recipe, dilate, measure, N
from net import Net
from check import load_split, summary

out, minutes = sys.argv[1], float(sys.argv[2])
seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
CAP, B, dev = int(os.environ.get("CAP", 5000)), int(os.environ.get("BATCH", 8)), "cuda"
LR, INIT = float(os.environ.get("LR", 2e-3)), os.environ.get("INIT", "")      # INIT: weights of an earlier run to start from
os.makedirs(out, exist_ok=True)


def work(q, k, n):
    i = 0
    while True:
        try:
            q.put(recipe([seed0 + 1, k, i]))
        except Exception as e:
            print("recipe", k, i, repr(e), flush=True)
        i += 1


class Pool:
    """Contact images on the GPU. New ones replace the oldest; noise is drawn again at every use."""
    def __init__(s, workers):
        s.img = torch.empty(CAP, N, N, device=dev)
        s.onset, s.cls, s.pitch = (torch.zeros(CAP, device=dev) for _ in range(3))
        s.reff = torch.zeros(CAP, N, device=dev)
        s.n = 0
        s.q = mp.Queue(workers * 3)
        for k in range(workers):
            mp.Process(target=work, args=(s.q, k, workers), daemon=True).start()
        threading.Thread(target=s.fill, daemon=True).start()

    def fill(s):
        st = torch.cuda.Stream()
        with torch.no_grad(), torch.cuda.stream(st):
            while True:
                r = s.q.get()
                im = dilate(r, dev); st.synchronize()
                i = s.n % CAP
                s.img[i], s.onset[i], s.cls[i], s.pitch[i] = im, r["onset"] if r["onset"] >= 0 else 10 ** 6, r["cls"], r["pitch"]
                s.reff[i] = torch.as_tensor(r["reff"], device=dev); st.synchronize()
                s.n += 1

    def batch(s, g):
        i = torch.randint(0, min(s.n, CAP), (B,), device=dev, generator=g)
        im = s.img[i].clone()
        f = torch.rand(B, device=dev, generator=g) < .5
        im[f] = im[f].flip(2)                                     # mirror image: a mirrored surface and a mirrored tip
        return measure(im, s.pitch[i], g), s.pitch[i], s.onset[i], s.cls[i].long(), s.reff[i]


def loss_fn(o, onset, cls, reff):
    y = torch.arange(N, device=dev)[None]
    bad = (y >= onset[:, None]).float()
    det = F.binary_cross_entropy_with_logits(o[..., 0], bad)
    w = bad * (0.3 + (y - onset[:, None]).clamp(0, 300) / 300); w[:, -1] += 100 * bad[:, -1]
    ce = F.cross_entropy(o[..., 1:5].reshape(-1, 4), (cls.clamp(min=1) - 1)[:, None].expand(-1, N).reshape(-1), reduction="none").view(-1, N)
    r = bad * ((cls == 1) | (cls == 2))[:, None]
    rad = F.smooth_l1_loss(o[..., 5] * 10, reff / 1.0, reduction="none", beta=2.0) / 10
    return det, (w * ce).sum() / w.sum().clamp(min=1), (r * rad).sum() / r.sum().clamp(min=1)


if __name__ == "__main__":
    torch.manual_seed(seed0); torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision("high")
    pool, dev_set = Pool(max(2, (os.cpu_count() if len(sys.argv) < 5 else int(sys.argv[4])) - 2)), load_split("train")
    net = Net().to(dev); ema = Net().to(dev)
    if INIT:
        net.load_state_dict(torch.load(INIT, weights_only=True))
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=.02, betas=(.9, .98))
    g = torch.Generator(dev).manual_seed(seed0)
    while pool.n < min(400, CAP):
        time.sleep(1)
    net.train(); print("pool started", pool.n, "cpus", os.cpu_count(), torch.cuda.get_device_name(), flush=True)
    def gpu_log():                                              # GPU use in the log once a minute (cluster rule: above 40 %)
        import subprocess
        while True:
            print("   gpu", subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip(), flush=True)
            time.sleep(60)
    threading.Thread(target=gpu_log, daemon=True).start()
    t0, it, acc, last = time.time(), 0, np.zeros(3), 0
    best, stale, patience = 1e9, 0, int(os.environ.get("PATIENCE", 4))    # stop when the development delay stops improving
    while True:
        u = (time.time() - t0) / 60 / minutes
        if u >= 1:
            break
        for q in opt.param_groups:
            q["lr"] = LR * min(1, (it + 1) / 500) * (.5 + .5 * math.cos(math.pi * u)) + 1e-6
        x, p, on, c, rr = pool.batch(g)
        with torch.autocast("cuda", torch.bfloat16):
            o = net(x, p)
        a, b, d = loss_fn(o.float(), on, c, rr)
        opt.zero_grad(set_to_none=True); (a + .3 * b + .5 * d).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            m = min(.999, (it + 1) / (it + 10))
            for q, w in zip(ema.parameters(), net.parameters()):
                q.lerp_(w, 1 - m)
            for q, w in zip(ema.buffers(), net.buffers()):
                q.copy_(w) if not q.is_floating_point() else q.lerp_(w, 1 - m)
        it += 1
        if it % 20 == 0:
            acc = .9 * acc + .1 * np.array([a.item(), b.item(), d.item()])
        if it % 100 == 0:
            print(f"{(time.time() - t0) / 60:6.1f} min  step {it}  losses {np.round(acc / (1 - .9 ** (it / 20)), 4)}  scans made {pool.n}  mem {torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)
        if time.time() - last > 600 and it > 200:
            last = time.time()
            torch.save(ema.state_dict(), f"{out}/net.pt")
            text = summary(ema.eval(), dev_set); print("   dev", text, flush=True)
            delay = float(text.split("latency mean ")[1].split()[0])
            best, stale = (delay, 0) if delay < best else (best, stale + 1)
            if stale >= patience:
                print("no better development delay for", patience, "checks: stop", flush=True); break
    torch.save(ema.state_dict(), f"{out}/net.pt")
    print("FINAL dev", summary(ema.eval(), dev_set), flush=True); print("TRAINED", flush=True); os._exit(0)

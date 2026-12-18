"""Run once, after the final choice: predict the 7 internal-test images. python predict_test.py NAME:SEED,SEED,... [NAME:...]
Prints the packed masks to the log (the cluster has no download); report.py turns them into scores. Several seeds: each one, and 'mean', their averaged probability."""
import base64, sys, zlib
import numpy as np, torch
from data import split
from experiments import CONFIGS
from nets import build
from train import OUT, dev, predict, tensors

x, _ = tensors(split("test"))
for job in sys.argv[1:]:
    name, seeds = job.split(":")
    cfg, probs = CONFIGS[name], {}
    for s in seeds.split(","):
        net = build(dict(cfg, weights=None)).to(dev)
        net.load_state_dict(torch.load(OUT / f"{name}_{s}.pt", weights_only=True))
        probs[s] = predict(net, x, cfg.get("tta", False)).cpu().numpy()
    probs["mean"] = np.mean(list(probs.values()), 0)
    for s, p in probs.items():
        for i, m in zip(split("test"), p > 0.5):
            print("MASK", name, s, i, base64.b64encode(zlib.compress(np.packbits(m).tobytes(), 9)).decode(), flush=True)

"""False-alarm rate on many clean scans that were used neither for training nor for the threshold.   python far_test.py [N_SIM] [REAL_DIR]

Two sets, all with a sharp tip from the first to the last line (feedback tails, drift, bow and noise as in training):
  simulated: N_SIM new scans on the twin's analytic surfaces and our drawn ones (new random seeds);
  real:      the test split of afMLevel-data (REAL_DIR with test_levelled_*.tiff and test_data_sources.csv), Pyne Lab
             images left out, each one scanned at 1 and at 5 nm per pixel. None of these files was used in training, but 30 of
             the 68 closely resemble a training image (see the README, false alarms).
Prints the share of scans whose probability reaches the threshold of tau.txt, with the exact 95 % interval, and saves the
highest probability of every scan to far_peaks.json."""
import csv, glob, json, os, sys
import numpy as np
import torch
import gen
from gen import tips, N
from net import Net
from real_surfaces import MIN_SIDE

dev = "cuda" if torch.cuda.is_available() else "cpu"
n_sim, real_dir = int(sys.argv[1]) if len(sys.argv) > 1 else 200, sys.argv[2] if len(sys.argv) > 2 else ""
tau = float(open("tau.txt").read())
net = Net().to(dev).eval(); net.load_state_dict(torch.load("net_run4.pt", map_location=dev, weights_only=True))
gen.WEIGHT[-1] = 0
g = torch.Generator(dev).manual_seed(1)
sharp = tips.TipState()


def interval(k, n):
    """Exact (Clopper-Pearson) 95 % interval of a share k of n, by bisection on the binomial sum."""
    from math import comb
    cdf = lambda p, m: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(m + 1))
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return lo
    low = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) < 0.025)
    high = 1.0 if k == n else solve(lambda p: cdf(p, k) > 0.025)
    return low, high


def peak(z, pitch):
    relief = float(np.ptp(z)); h = min(tips.half_width_px([sharp], pitch, max(relief, 1e-3)), 140)
    r = dict(z=z, pitch=pitch, states=[sharp], index=np.zeros(N, np.int64), h=h, relief=relief, kern=None)
    with torch.no_grad():
        x = gen.measure(gen.dilate(r, dev)[None], torch.tensor([pitch], device=dev), g)
        p = torch.sigmoid(net(x, torch.tensor([pitch], device=dev))[0, :, 0])
    return float(p.max()), int(p.argmax())


out = {"tau": tau, "simulated": [], "real": []}
for k in range(n_sim):
    rng = np.random.default_rng([311, k]); pitch = 1.0 if k % 2 else 5.0
    z, kind = gen.surface(rng, pitch)
    out["simulated"].append((gen.KINDS[kind], pitch, *peak(z, pitch)))
if real_dir:
    import tifffile
    for r in csv.DictReader(open(f"{real_dir}/test_data_sources.csv", encoding="latin-1")):
        f = f"{real_dir}/" + r["new_name"].replace("image", "levelled")
        if "Pyne" in r["Source"] or not os.path.exists(f):
            continue
        z = np.asarray(tifffile.imread(f), np.float32)
        if z.ndim != 2 or min(z.shape) < MIN_SIDE or not np.isfinite(z).all() or not 0.5 < np.ptp(z) < 300:
            continue
        m = min(z.shape); i, j = (z.shape[0] - m) // 2, (z.shape[1] - m) // 2
        z = torch.nn.functional.interpolate(torch.from_numpy(z[i:i + m, j:j + m].copy())[None, None], (N, N), mode="bicubic")[0, 0].numpy()
        lo, hi = np.percentile(z, [0.05, 99.95]); z = np.clip(z - np.median(z), lo - np.median(z), hi - np.median(z))
        z *= min(1.0, 110.0 / max(float(np.ptp(z)), 1e-6))
        for pitch in (1.0, 5.0):
            out["real"].append((r["new_name"], pitch, *peak(np.ascontiguousarray(z), pitch)))
for name in ("simulated", "real"):
    v = out[name]
    if v:
        k = sum(q[2] >= tau for q in v); lo, hi = interval(k, len(v))
        print(f"{name}: {k} of {len(v)} clean scans alarm at threshold {tau:.4f} = {100 * k / len(v):.1f} % (95 % interval {100 * lo:.1f} to {100 * hi:.1f} %)")
        print("   highest probabilities:", [(q[0], q[1], round(q[2], 4)) for q in sorted(v, key=lambda q: -q[2])[:6]])
json.dump(out, open("far_peaks.json", "w"))

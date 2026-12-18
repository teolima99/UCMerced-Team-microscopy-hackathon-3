"""Task 5 from scan images alone (no force curves): what can be said about the tip radius?
python tip_image.py run (needs the twin, resumable) | python tip_image.py (table from results/tip_image.json and tip_image.npz)
python tip_image.py read auto_out/image.npz : radius from an image made by auto.py --task 1 with the standard probe (k 3.43 N/m, Q 120; valid for no other setting or probe)
Every scan uses the fixed setting of task 1 (0.25 V, 75 %, gain 30, 1 Hz), 1 um, 256 points, 6 lines, standard probe. Two readings:
phase    median phase of the image; more loss per cycle with a blunter tip. Calibrated on 8 scans with known radius (samples 60-67); it reads the twin's loss model.
shape    a sphere of radius R rounds the top of a step: h(x) = d - R + sqrt(R^2 - x^2) beyond its edge. R is fitted to the flanks in the height image; no calibration, steps only.
Cases 8-27 (samples 68-87, random surface and radius) were scanned after the readings were written, and used only for the test."""
import json, sys
import numpy as np
from control import OUT
F, RAW, N = OUT / "tip_image.json", OUT / "tip_image.npz", 28; CAL = np.geomspace(5, 60, 8)


def case(i):
    from bench import sample
    r = np.random.default_rng(900 + i); s = sample(60 + i)
    if i >= 8 and i % 2: s = dict(profile=("lamellar", "sinusoidal", "blazed", "flat")[(i // 2) % 4], depth=float(r.uniform(4e-9, 25e-9)), pitch=float(r.uniform(150e-9, 400e-9)), E_sample=float(np.exp(r.uniform(np.log(1e8), np.log(3e10)))), roughness_rms=float(r.uniform(.2e-9, 1e-9)))
    return dict(s, tip_radius=float(CAL[i] if i < 8 else np.exp(r.uniform(np.log(6), np.log(50)))) * 1e-9)


def measure():
    from control import Probe
    from twin import again, connect
    t = connect(); R = json.load(open(F)) if F.exists() else []; A = dict(np.load(RAW)) if RAW.exists() else {}
    for i in range(len(R), N):
        s = case(i)
        def go():
            t.free(); t.reset_parameters(); p = Probe(t, params=s, points=256, budget=12, start=(.25, .75, 30.)); rows = []
            try:
                for _ in range(7): p.run.next(scan=p.scan()); rows.append(next(p.it))
            finally: p.close()
            return rows[1:]
        rows = again(go, t); A[str(i)] = np.array([[[r.data[c][d] for d in r.data[c]] for c in ("Height", "Phase")] for r in rows], np.float32); R.append(dict(case=i, **s)); np.savez_compressed(RAW, **A); json.dump(R, open(F, "w")); print(i, s["profile"], round(s["tip_radius"] * 1e9, 1), "median phase", np.median(A[str(i)][:, 1]), flush=True)


def radius(phase):
    """Radius in nm from the median phase of an image at the fixed setting: interpolation between the 8 calibration scans."""
    R = json.load(open(F))[:8]; A = np.load(RAW); cal = np.array([np.median(A[str(r['case'])][:, 1]) for r in R]); return float(np.exp(np.interp(np.median(phase), cal, [np.log(r['tip_radius'] * 1e9) for r in R])))


def shape(h, dx):
    """h: lines x 2 directions x points, in nm. Least squares of the rounded flank over radius and edge position, for every step; the median radius. None without steps."""
    out, g = [], np.geomspace(3, 80, 60)
    for z in h.mean(1):                              # trace and retrace averaged: the loop's lag has opposite signs
        lo, hi = np.percentile(z, (10, 90)); mid = (lo + hi) / 2; up = z > mid
        if hi - lo < 3: continue
        for j in np.flatnonzero(up[1:] != up[:-1]):
            s = 1 if up[j] else -1; n = int(60 / dx); idx = (j if s > 0 else j + 1) + s * np.arange(-4, n)
            if idx.min() < 0 or idx.max() >= len(z): continue
            y = z[idx]; end = np.flatnonzero(y > mid); end = end[end > 5]; y = y[:end[0] - 3] if len(end) else y        # up to the next line
            top, d = np.median(y[:3]), 0.
            if len(y) < 8: continue
            x = np.arange(len(y)) * dx; base = np.median(y[-3:]); d = top - base; best = (np.inf, None)
            if d < 3: continue
            for R in g:
                for x0 in np.arange(-1, 5, .25) * dx + 4 * dx - R ** .5: u = np.clip(x - x0, 0, R); m = np.maximum(base, top - R + np.sqrt(R * R - u * u)); e = np.sum((y - m) ** 2); best = min(best, (e, R))
            out.append(best[1])
    return float(np.median(out)) if len(out) >= 3 else None


def report():
    R = json.load(open(F)); A = np.load(RAW); ph = np.array([np.median(A[str(r["case"])][:, 1]) for r in R]); true = np.array([r["tip_radius"] * 1e9 for r in R]); cal = ph[:8]; o = np.argsort(cal); print("calibration, radius (nm) and median phase:", [(round(a, 1), round(b, 1)) for a, b in zip(true[:8], cal)]); rows = []
    for r, f, T in zip(R, ph, true):
        rows.append((r["case"], r["profile"], T, float(np.exp(np.interp(f, cal[o], np.log(true[:8])[o]))), shape(A[str(r["case"])][:, 0] * 1e9, 1000 / 256)))
    for c, n, T, a, b in rows: print(f"{c:2d} {n:11s} true {T:5.1f} nm | phase {a:5.1f} ({100 * (a / T - 1):+4.0f} %) | shape " + (f"{b:5.1f} ({100 * (b / T - 1):+4.0f} %)" if b else "no steps"))
    for name, j in (("phase", 3), ("shape", 4)):
        e = np.array([abs(100 * (q[j] / q[2] - 1)) for q in rows if q[0] >= 8 and q[j]]); print(f"{name}: {len(e)} answers of {sum(q[0] >= 8 for q in rows)} test cases, median |error| {np.median(e):.0f} %, worst {e.max():.0f} %, within 20 %: {int((e <= 20).sum())}")
    e = np.array([abs(100 * (25 / q[2] - 1)) for q in rows if q[0] >= 8]); print(f"always answering the twin's default, 25 nm: median |error| {np.median(e):.0f} %, worst {e.max():.0f} %")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]: measure()
    elif sys.argv[1:2] == ["read"]: print(f"tip radius {radius(np.load(sys.argv[2])['Phase']):.1f} nm (20 test cases: median error 8 %, worst 17 %)")
    else: report()

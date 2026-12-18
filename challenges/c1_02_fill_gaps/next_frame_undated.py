"""The frozen planning rule of next_frame.py on the three recordings without a date. Nothing is tuned here.

The file names carry only a number: "001.gwy.tiff", "002.gwy (2).tiff", "02.gwy.tiff". First the numbers are checked to be the time order.
The rule, its parameters, the lines cut (3), the lines never measured and the 6-frame blocks are those of next_frame.py.
Fixed before the ranges were computed (the averages at 25 % and 40 % were known from a first run): a recording counts as a gain at 25 % or 40 % only if the upper end of its 95 % range is below 1.

usage: python next_frame_undated.py > results/next_frame_undated.txt       one process, no network; also writes results/next_frame_undated_rows.csv"""
import os, re, csv, json
import numpy as np
from PIL import Image
import next_frame as N

NAMES = {"001-093": r"(\d{3})\.gwy\.tiff", "002-052 (2)": r"(\d{3})\.gwy \(2\)\.tiff", "02-33": r"(\d\d)\.gwy\.tiff"}


def recording(pattern):
    """[(number, file, raw image)] in the order of the numbers"""
    z = [(int(m[1]), f) for f in os.listdir(N.DATA) if (m := re.fullmatch(pattern, f))]
    return [(n, f, np.array(Image.open(os.path.join(N.DATA, f)))) for n, f in sorted(z)]


def order(z):
    """Correlation of two images against the distance of their numbers; share of images whose most similar image is at most 2 numbers away."""
    X = np.stack([a.ravel() for _, _, a in z]).astype(np.float32); R = np.corrcoef(X); n = np.array([k for k, _, _ in z]); L = abs(n[:, None] - n)
    best = (R - 2 * np.eye(len(n))).argmax(1); near = np.mean(L[np.arange(len(n)), best] <= 2); chance = np.mean(((L <= 2).sum(1) - 1) / (len(n) - 1))
    jump = [f"{n[i]}-{n[i + 1]} ({R[i, i + 1]:.2f})" for i in range(len(n) - 1) if R[i, i + 1] < .5]
    return ", ".join(f"{g} apart {R[L == g].mean():.2f}" for g in (1, 2, 5, 10, 20)) + f"; most similar image at most 2 numbers away: {near:.0%} (by chance {chance:.0%}); neighbours below 0.5: {jump or 'none'}"


def seen(z):
    """Highest correlation of these images with any image used for tuning (June 4-5 and 9-11, 2020), as it is or mirrored in either direction: 1 would be a repeated image."""
    unit = lambda a: (a - a.mean()) / np.linalg.norm(a - a.mean())
    X = np.stack([unit(a.astype(np.float32)).ravel() for _, _, a in z]); best = []
    for f in os.listdir(N.DATA):
        if not f.startswith(("2020-06-04", "2020-06-05", "2020-06-09", "2020-06-10", "2020-06-11")): continue
        a = np.array(Image.open(os.path.join(N.DATA, f))).astype(np.float32)
        if a.shape == z[0][2].shape: best += [float((X @ unit(b).ravel()).max()) for b in (a, a[::-1], a[:, ::-1], a[::-1, ::-1])]
    return f"{max(best):.2f} ({len(best) // 4} images)" if best else "no tuning image has this size"


def sequences(name, crop=3):
    """Same conditions as next_frame.sequences, without the clock: a sequence breaks after more than 4 numbers."""
    out, last, raw = [], None, None
    for n, f, a in recording(NAMES[name]):
        if (a.std(1) == 0).mean() > .5: continue
        twice, raw = N.same_lines(a, raw) > .5, a
        if twice: continue
        x = N.norm01(a); x = x[crop:len(x) - crop]
        if last is None or n - last[0] > 4 or x.shape != last[1]: out.append((name, [], []))
        out[-1][1].append(f); out[-1][2].append(x); last = (n, x.shape)
    return [s for s in out if len(s[1]) > 1]


def spread(a, b, block=6):
    """95 % range of mean(b) / mean(a), blocks of neighbouring frames drawn again (as for June 16-17 in next_frame.py)"""
    rng = np.random.default_rng(0); n = len(a); i = (rng.integers(n - block + 1, size=(10000, n // block + 1))[:, :, None] + np.arange(block)).reshape(10000, -1)[:, :n]
    return np.percentile(b[i].mean(1) / a[i].mean(1), [2.5, 97.5])


if __name__ == "__main__":
    P = json.load(open(f"{N.HERE}/results/next_frame_params.json")); T = np.array(P["table"]); par = P["planned"]["par"]; keep = []
    print("frozen parameters (prior, unc, smooth)", par, "\n\nAre the numbers the time order? Correlation of whole images")
    for k, p in NAMES.items(): z = recording(p); print(f"   {k:12s} {len(z)} files of {z[0][2].shape}: {order(z)}; best match with a tuning image: {seen(z)}", flush=True)
    for crop in (3, 0):
        for k in NAMES:
            S = sequences(k, crop); B = {q: P.get(q, P["planned"])["beta"] for q in N.RULES}
            rows = [r for s in S for f in N.BUDGETS for q in N.RULES for r in N.run(s, f, q, B[q], par, T)]
            more = [r for s in S for f in np.arange(.1, .96, .05).round(2) for r in N.run(s, f, "even", 0., par, T)]
            print(f"\n{k}, {crop} lines cut at top and bottom: {len(S)} sequence(s), {sum(len(s[1]) - 1 for s in S)} frames planned. Mean squared error x 0.001 on the lines not measured\n" + " " * 44 + "".join(f"{f:8.0%}" for f in N.BUDGETS))
            for q in N.RULES: print(f"{N.SHOWN[q]:44s}" + "".join(f"{np.mean([r['mse'] for r in rows if r['policy'] == q and r['budget'] == f]) * 1e3:8.3f}" for f in N.BUDGETS))
            full = lambda X: np.mean([r["mse"] * (1 - r["measured"] / r["lines"]) for r in X])                      # per pixel of the whole image
            bs = sorted({r["budget"] for r in more}); cur = np.array([full([r for r in more if r["budget"] == z]) for z in bs])
            for f in N.BUDGETS:
                n, m, better, a, b = N.ratio(rows, f); lo, hi = spread(a, b); l2, h2 = spread(a, b, min(12, n // 2)); s = N.ratio(rows, f, "even, shifted")[1]; w = np.argsort(b / a)[-1]
                need = np.interp(-full([r for r in rows if r["policy"] == "planned" and r["budget"] == f]), -cur, bs)
                print(f"   {f:.0%}: planned / even {m:.2f} (95 % range {lo:.2f}-{hi:.2f}; blocks of 12 frames {l2:.2f}-{h2:.2f}), median of the frames {np.median(b / a):.2f}, better in {better:.0%} of {n}; "
                      f"first half {b[:n // 2].mean() / a[:n // 2].mean():.2f}, second half {b[n // 2:].mean() / a[n // 2:].mean():.2f}; against shifted even lines {s:.2f}; even lines need {need:.0%}; "
                      f"worst frame {[r['name'] for r in rows if r['policy'] == 'even' and r['budget'] == f][w]} {b[w] / a[w]:.2f}", flush=True)
            if crop == 3: keep += rows
    with open(f"{N.HERE}/results/next_frame_undated_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, [k for k in keep[0] if k != "rows"], extrasaction="ignore"); w.writeheader(); w.writerows(keep)

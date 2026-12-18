"""The trained networks inside the next-frame test, and the filling tables.
usage: python next_frame_net.py PROCESSES [all]   (CPU is enough; uses the networks in OUT if trained there, else those in weights/; needs results/next_frame_params.json)
"all": without our choices about the data (no line cut, the stopped scan kept); only the filling tables and the lines chosen inside the frame.

1. Next frame: the network fills instead of straight interpolation, and its own stated error replaces the table of average gap errors
   (variance 2 b^2 of the Laplace spread, weight 1, nothing tuned). Recordings C and D.
2. Filling: three days of 2022 that the networks never saw. Apart: June 17, 2020, the same recording as June 16, which chose the training step that was kept
   and the scale of the stated error. Left out: June 11, 2020, which continues without a pause a recording that the networks were trained on."""
import json, sys, collections, multiprocessing as mp
import numpy as np, torch
torch.set_num_threads(1)
ALL = sys.argv[2:] == ["all"]; sys.argv, NP = [sys.argv[0]], int(sys.argv[1])
import next_frame as N
import evaluate_all as E                      # loads the images and the networks

CROP = 0 if ALL else 3                                      # the first line of most scans is an artefact: three lines are cut at the top and at the bottom


TWICE = {n for s in N.sequences(0, 1, 1) for n in s[1]} - {n for s in N.sequences(0, 1) for n in s[1]}


def clean(names, arrs):
    """Cuts the lines, leaves out the stopped scan and every scan saved twice."""
    out = []
    for n, a in zip(names, arrs):
        if "2020-06-17_02-01-52" in n and not ALL or n.startswith("20") and n in TWICE: continue
        out.append((n, a[CROP:len(a) - CROP]))
    return [o[0] for o in out], [o[1] for o in out]


E.ser = {k: clean(*v) for k, v in E.ser.items()}
P = json.load(open(f"{N.HERE}/results/next_frame_params.json")); T = np.array(P["table"]); PAR = P["planned"]["par"]


def net_loop(job):
    """Closed loop with the network. policy: even | planned (table) | planned, network error | fill only (the lines of the rule without network)."""
    (rec, names, X), frac, policy = job; H = len(X[0]); K = int(round(frac * H)); out = []
    prior = np.array([0 if g < 2 else T[g, 1:g].sum() for g in range(N.G)])
    ref = N.run((rec, names, X), frac, "planned", P["planned"]["beta"], PAR, T)
    def fill(x, rows, prev=None):
        known = np.zeros(x.shape, bool); known[rows] = True
        mu, b = E.net(np.where(known, x, 0).astype(np.float32), known, prev)
        return np.where(known, x, np.clip(mu, 0, 1)).astype(np.float32), np.where(known, 0, 2 * b ** 2).mean(1), known
    rows = N.even(H, K); p, v, _ = fill(X[0], rows)
    for t in range(1, len(X)):
        if policy == "lines of the simple rule": rows = np.array(list(map(int, ref[t - 1]["rows"].split())))
        elif policy == "planned, network error":
            C, top, bot = N.smooth_cost(*N.gap_cost(p, v), PAR[2]); top[1:] = np.inf; bot[:-1] = np.inf
            rows, _ = N.plan(C + PAR[0] * prior[None], top, bot, K)
        r = dict(recording=rec, budget=frac, policy=policy, name=names[t])
        p, v, known = fill(X[t], rows)
        r["mse"] = float(((p - X[t]) ** 2)[~known].mean()); r["linear"] = float(((N.linear(X[t], rows) - X[t]) ** 2)[~known].mean()); out.append(r)
    return out


_mask = E.scar.make_mask


def one_image(job):
    k, item = job; E.pick = lambda keys, n, seed: [item]
    E.scar.make_mask = lambda shape, spec, seed: _mask(shape, spec, seed=seed + k)          # another random mask for every image
    return E.run_table([], "", 1)


if __name__ == "__main__":
    S = [s for s in N.sequences(CROP) if s[0] not in N.TUNE and not any(d in s[0] for d in ("01-25", "02-18", "04-25", "03-11", "04-19"))]      # 2022 training and validation days left out
    with mp.get_context("fork").Pool(NP) as pool:
        rows = [] if ALL else [r for o in pool.imap_unordered(net_loop, [(s, f, q) for s in S for f in N.BUDGETS for q in ("even", "lines of the simple rule", "planned, network error")], chunksize=1) for r in o]
        if not ALL: print("NEXT FRAME WITH THE NETWORK, 3 lines cut at top and bottom (MSE x1e-3 on skipped lines; linear = straight interpolation on the same lines)")
        for rec in () if ALL else ("C", "D"):
            for f in N.BUDGETS:
                for q in ("even", "lines of the simple rule", "planned, network error"):
                    z = [r for r in rows if r["recording"][0] == rec and r["budget"] == f and r["policy"] == q]
                    print(f"{rec} {f:.2f} {q:26s} n={len(z):3d} network {np.mean([r['mse'] for r in z]) * 1e3:7.3f}  linear {np.mean([r['linear'] for r in z]) * 1e3:7.3f}", flush=True)
        keys = E.sp["test"]; items = E.pick(keys, 999, 0)
        print("\nFILLING,", "no line cut, stopped scan kept" if ALL else "3 lines cut at top and bottom, stopped scan left out", {k: len(E.ser[k][0]) for k in keys}, "with previous frame", sum(i[2] is not None for i in items), flush=True)
        res = pool.map(one_image, list(enumerate(items)), chunksize=1)
    rows = [r for a, _ in res for r in a]
    for tag, sel in (("2022 (independent)", lambda n: n.startswith("2022")), ("2020-06-17 (same recording as a validation day)", lambda n: n.startswith("2020"))):
        sub = [r for r in rows if sel(r["name"])]; print("\n#####", tag, len({r["name"] for r in sub}), "frames"); E.print_table(sub)
        have = {r["name"] for r in sub if r["method"] == "unet+prev"}
        for pat in list(E.LEVELS) + [None]:                                  # like for like: only frames that have a previous frame
            print(f"same frames {str(pat):13s}", {m: round(float(np.mean([r["MSE"] for r in sub if r["method"] == m and r["name"] in have and (pat is None or r["pattern"] == pat)])) * 1e3, 2) for m in ("linear", "biharmonic", "unet", "unet+prev")})
    for tag, y in (("2022, INDEPENDENT", "2022"), ("2020-06-17", "2020")):
        E.calibration([c for (_, i), (_, b) in zip(enumerate(items), res) if i[0].startswith(y) for c in b], 0.874, tag + " (s from validation)")
    torch.set_num_threads(NP)
    for tag, y in (("2022, INDEPENDENT", "2022"), ("2020-06-17", "2020")):
        print("\nLINES CHOSEN INSIDE THE FRAME,", tag); E.scan_prediction([k for k in keys if y in k], 999)

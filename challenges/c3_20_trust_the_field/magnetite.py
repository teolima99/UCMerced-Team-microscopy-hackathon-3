"""python magnetite.py BIN4.npz -> results/magnetite.csv, results/magnetite_summary.csv, real.png
The rule, unchanged, on real repeated frames of a magnetite cube on a film (file made by magnetite_prepare.py), without and with the check on the areas without
specimen. The true phase is not known. Three comparisons: later frames (is it repeatable?), the phase published by the data authors, and the empty corners.
Last, the reference frames against each other: there the truth is zero everywhere."""
import csv, sys
from itertools import combinations
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from trust import LOOKS, TOL, Geometry, analyse, decide
import scenes                                                       # puts the kit on the path
from holo_challenge.core import estimate, reconstruct

N, CAR = 128, (27, 19)
d = np.load(sys.argv[1]); O, R, P, BF = d["O"], d["R"], d["published"], d["brightfield"]
geo = Geometry((N, N), CAR, 8)                                      # rectangles, filter and tolerance of the kit
corner = Geometry((N, N), CAR, 8); g = np.zeros((N, N)); g[16:59, 80:112] = 1; g[16:59, 16:48] = -1       # same rectangles, higher in the window, to fit the corner
corner.g, corner.path = g / g.clip(0).sum(), (slice(16, 59), slice(16, 112))
H, W = O.shape[1:]
S = lambda A, r, c: np.array([geo.spectrum(x[r:r + N, c:c + N]) for x in A])
TILES = [(r, c) for r in range(32, H - N - 16, N) for c in range(16, W - N - 16, N)]


def empty_corners():
    """In each film-free corner, the place of the same two rectangles farthest from the film."""
    level = (np.median(BF) + np.percentile(BF, 97)) / 2             # half way between film and empty area
    vac = gaussian_filter(BF, 3)[:H // 2, :W // 2] > level
    dist = distance_transform_edt(vac) * 2                          # pixels of the summed image to the nearest film
    out = []
    for rows, cols in ((range(0, H // 2, 8), range(0, W // 2, 8)), (range(H // 2, H - N, 8), range(W // 2, W - N, 8))):
        best = max(((dist[(r + 16) // 2:(r + 60) // 2, (c + 16) // 2:(c + 112) // 2].min(), r, c) for r in rows for c in cols))
        out.append(best)
    return out


def published(r, c, geo=geo):
    p = P[r // 2:r // 2 + N // 2, c // 2:c // 2 + N // 2].repeat(2, 0).repeat(2, 1)
    return geo.measure(p), p.std()


def replay(A, B, tile, geo, empty=()):
    """Our rule without and with the check, and the kit's rule, on pairs A[k], B[k]."""
    Da, Db, E = S(A, *tile), S(B, *tile), [(S(A, *t), S(B, *t)) for t in empty]
    out = []
    for check in (False, True):
        for n in LOOKS:
            q = analyse(Da[:n], Db[:n], geo)
            dec, why = decide(q, n, empty=[analyse(a[:n], b[:n], corner) for a, b in E] if check else ())
            if dec != "acquire_more": break
        out.append((q, dec, why, n))
    return out


def kit(A, B, tile, shift=0):
    r, c = tile
    rec = [reconstruct(a[r:r + N, c:c + N], b[r:r + N, c:c + N], CAR, 8) for a, b in zip(A, B)]
    for n in LOOKS:
        k = estimate([np.roll(x.phase, shift, 0) for x in rec[:n]], [x.visibility for x in rec[:n]])
        if k["decision"] != "acquire_more": break
    return k, n


def cube_field(row, column, edge, centre=(456, 454), pixel=0.5809e-9):
    """Largest difference between two points 64 pixels apart, for a uniformly magnetised magnetite cube (4.8e5 A/m) seen as a dipole, over all directions in the image."""
    k = 1.519e15 * 2e-7 * 4.8e5 * edge ** 3                         # e/hbar * mu0/(2 pi) * moment
    y, x = (row - centre[0]) * pixel, (column - centre[1]) * pixel + np.array([32, -32]) * pixel
    return k * np.hypot(*(np.diff(q / (x ** 2 + y ** 2))[0] for q in (y + 0 * x, x)))


def figure(rows):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GREEN, RED, YELLOW = "#2ca25f", "#e0301e", "#ffe04d"
    y, x = (np.fft.fftfreq(n) * n for n in (H, W)); low = np.exp(-(np.hypot(y[:, None], x[None]) / 40) ** 4)
    car = (round(CAR[0] * H / N), round(CAR[1] * W / N))
    z = sum(np.fft.ifft2(np.roll(np.fft.fft2(O[k]), (-car[0], -car[1]), (0, 1)) * low) * np.conj(np.fft.ifft2(np.roll(np.fft.fft2(R[k]), (-car[0], -car[1]), (0, 1)) * low)) for k in range(4))
    z = z * np.exp(-1j * np.angle(z[500:560, 100:300].sum()))
    fig, ax = plt.subplots(2, 2, figsize=(13, 13.4), layout="constrained"); ax = ax.ravel()
    lo, hi = np.percentile(O[0], (1, 99))
    for a, t in zip(ax, ("a  Real hologram, 1 of 30: magnetite cube on a film", "b  Our phase after 4 pairs: the film is not flat", "c  Right minus left (mrad), without the check", "d  With the check on the two empty corners (yellow)")):
        a.set_title(t, fontsize=15, loc="left"); a.set_xticks([]); a.set_yticks([])
        if a is not ax[1]: a.imshow(O[0], cmap="gray", vmin=lo, vmax=hi if a is ax[0] else hi * 1.6)
    ax[0].text(330, 560, "cube", color="w", fontsize=14, weight="bold"); ax[0].text(60, 700, "film", color="w", fontsize=14, weight="bold")
    for px, py in ((20, 50), (740, 900)): ax[0].text(px, py, "empty", color="w", fontsize=14, weight="bold")
    ax[0].plot([60, 60 + 100 / 0.5809], [920, 920], "w", lw=5); ax[0].text(60, 900, "100 nm", color="w", fontsize=13, weight="bold")
    im = ax[1].imshow(np.angle(z), cmap="twilight", vmin=-np.pi, vmax=np.pi); fig.colorbar(im, ax=ax[1], label="phase (rad, jumps by 2 pi)", shrink=0.8)
    for a, key in ((ax[2], "decision"), (ax[3], "decision_with_check")):
        for r in rows:
            k, ok = r["kind"] == "empty corner", r[key] == "accept"
            if k and key == "decision": continue
            top, h = (r["row"] + 16, 43) if k else (r["row"] + 2, N - 4)
            left, w = (r["column"] + 16, 96) if k else (r["column"] + 2, N - 4)
            c = YELLOW if k else GREEN if ok else RED
            a.add_patch(plt.Rectangle((left, top), w, h, fill=False, ec=c, lw=3))
            if k: left, top = (left + 150, top - 8) if r["row"] < H // 2 else (left, top - 48)      # the number beside the small box
            a.text(left + w / 2, top + h / 2, f"{1e3 * r['value']:+.0f}\n±{1e3 * r['bar']:.0f}", color=c if k else "w", fontsize=11, weight="bold", ha="center", va="center", linespacing=1)
        n = [r[key] for r in rows if r["kind"] != "empty corner"].count("accept")
        a.set_xlabel(f"green: accepted ({n} of {len(TILES)} places), red: refused", fontsize=13)
    fig.savefig("real.png", dpi=75)


if __name__ == "__main__":
    corners = empty_corners(); print("empty corners: distance to film, row, column", corners)
    empty = [(r, c) for _, r, c in corners]
    rows, summary = [], []
    for kind, tiles in (("empty corner", empty), ("tile", TILES)):
        for t in tiles:
            g, shift = (corner, N // 3 - 16) if kind == "empty corner" else (geo, 0)
            (q, dec, why, n), (_, dec2, why2, n2) = replay(O[:16], R[:16], t, g, empty)
            late = analyse(S(O[16:], *t), S(R[16:], *t), g)
            k, m = kit(O[:16], R[:16], t, shift)
            p, spread = published(*t, g)
            rows.append(dict(kind=kind if kind != "tile" else "film" if spread < 0.25 else "cube or film edge", row=t[0], column=t[1], value=q["value"], bar=q["half"], decision=dec, flags="|".join(q["flags"]), pairs=n,
                             decision_with_check=dec2, reason=why2, pairs_with_check=n2, later_14_pairs=late["value"], later_bar=late["half"], published=p,
                             kit_value=k["estimate_rad"], kit_bar=k["half_width_rad"], kit_decision=k["decision"], kit_pairs=m))
    with open("results/magnetite.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows([{a: (f"{b:.5g}" if isinstance(b, (float, np.floating)) else b) for a, b in r.items()} for r in rows])
    for kind in ("empty corner", "film", "cube or film edge"):
        q = [r for r in rows if r["kind"] == kind]; a = lambda k: np.array([r[k] for r in q], float)
        ok, okk = (np.array([r[k] == "accept" for r in q]) for k in ("decision", "kit_decision"))
        summary.append(dict(places=kind, number=len(q), accepted=ok.sum(), accepted_with_check=sum(r["decision_with_check"] == "accept" for r in q), accepted_by_kit=okk.sum(),
                            mean_value=a("value").mean(), mean_bar=a("bar").mean(), mean_published=a("published").mean(), rms_from_later=np.sqrt(np.mean((a("value") - a("later_14_pairs")) ** 2)),
                            accepted_over_30mrad_from_later=(ok & (abs(a("value") - a("later_14_pairs")) > TOL)).sum(), accepted_over_30mrad_from_published=(ok & (abs(a("value") - a("published")) > TOL)).sum(),
                            kit_mean_value=a("kit_value").mean(), kit_mean_pairs=a("kit_pairs").mean()))
    # reference against reference: zero is true everywhere, so the check should let results pass. 7 groups of 4 frames, every two groups once
    G = {t: [S(R[4 * i:4 * i + 4], *t) for i in range(7)] for t in empty}
    alarm = {(i, j): any(abs(e["value"]) > e["half"] for e in (analyse(G[t][i], G[t][j], corner) for t in empty)) for i, j in combinations(range(7), 2)}
    held, acc, acc2, wrong = [], [], [], []
    for t in TILES:
        D = [S(R[4 * i:4 * i + 4], *t) for i in range(7)]
        for i, j in alarm:
            q = analyse(D[i], D[j], geo); a = decide(q, 4)[0] == "accept"
            held.append(abs(q["value"]) <= q["half"]); acc.append(a); acc2.append(a and not alarm[i, j]); wrong.append(a and abs(q["value"]) > TOL)
    summary.append(dict(places="reference against reference", number=len(acc), accepted=sum(acc), accepted_with_check=sum(acc2), mean_published=0, accepted_over_30mrad_from_published=sum(wrong)))
    print("reference/reference: refused by the check", sum(alarm.values()), "of", len(alarm), "pairs of groups", [k for k in alarm if alarm[k]], "; bar holds", np.mean(held))
    with open("results/magnetite_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, summary[0].keys(), restval=""); w.writeheader()
        w.writerows([{a: (f"{b:.4g}" if isinstance(b, (float, np.floating)) else b) for a, b in r.items()} for r in summary])
    print(open("results/magnetite_summary.csv").read())
    q = [r for r in rows if r["kind"] == "film"]; e = np.array([r["value"] - r["published"] for r in q])
    print("film: ours", min(r["value"] for r in q), max(r["value"] for r in q), "| ours minus published: mean %.4f, scatter %.4f, from %.4f to %.4f" % (e.mean(), e.std(), e.min(), e.max()))
    for r in rows:
        if r["kind"] != "film": print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})
    print("largest phase difference from the cube's own field, rad:", {f"edge {e} nm, {n}": round(cube_field(y, x, e * 1e-9), 4) for e in (50, 60, 70) for n, (y, x) in
          dict(corner1=(37, 88), corner2=(812, 855), beside=(456, 654)).items()})
    figure(rows)

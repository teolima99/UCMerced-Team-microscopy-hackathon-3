"""Split by field: images that overlap (audit.py, correlation above 0.82 or tiles side by side) stay together in training; validation is drawn from the rest.
Also compares the two hand-made masks of the same field: how well do the labels agree with each other?"""
import json
import numpy as np
from data import HERE, load, names
from metrics import image_row, summary

# image, image, shift in rows and columns (from audit.py, refined below by +-3 pixels)
PAIRS = [(58, 146, -2, 82), (41, 82, -116, 52), (29, 85, -114, -428), (50, 55, 2, 486), (26, 147, -114, 74), (27, 148, -114, 74), (157, 158, 4, -324),
         (49, 55, 2, -24), (149, 152, 8, 8), (47, 52, -2, -10), (24, 28, -6, -20), (120, 123, -76, -74)]
TILES = [(30, 31), (31, 32), (62, 63), (70, 71), (34, 35), (143, 144)]


def common(a, b, r, c):
    """Parts of a and b that show the same area: pixel (i, j) of a is pixel (i + r, j + c) of b."""
    n = 512
    i, j = slice(max(0, -r), min(n, n - r)), slice(max(0, -c), min(n, n - c))
    return a[i, j], b[i.start + r:i.stop + r, j.start + c:j.stop + c]


if __name__ == "__main__":
    rows = []
    print("pair, shift, image correlation, overlap, agreement of the two masks (IoU of martensite), martensite fraction in each")
    for a, b, r, c in PAIRS:
        (xa, ya), (xb, yb) = load(f"train/{a}"), load(f"train/{b}")
        best = max((np.corrcoef(*[p.astype(float).ravel() for p in common(xa, xb, r + i, c + j)])[0, 1], r + i, c + j) for i in range(-3, 4) for j in range(-3, 4))
        ma, mb = common(ya, yb, *best[1:])
        ma, mb = np.where(mb == 255, 255, ma), np.where(ma == 255, 255, mb)
        row = image_row(np.where(ma == 255, 0, ma), mb)
        s = summary([row])
        print(a, b, best[1:], f"{best[0]:.3f}", f"{100 * ma.size / 512 ** 2:.0f} %", f"IoU {s['IoU_martensite']:.3f}", f"{row['frac_pred']:.1f} {row['frac_gt']:.1f}")
        rows.append(row)
    s = summary(rows)
    print("all pairs:", {k: round(float(v), 3) for k, v in s.items()})
    linked = {i for p in PAIRS for i in p[:2]} | {i for p in TILES for i in p}
    train = [n for n in names() if n.startswith("train")]
    free = [n for n in train if int(n.split("/")[1]) not in linked]
    val = sorted(np.random.default_rng(0).choice(free, 20, replace=False).tolist(), key=lambda n: int(n.split("/")[1]))
    other = sorted(np.random.default_rng(1).choice([n for n in free if n not in val], 20, replace=False).tolist(), key=lambda n: int(n.split("/")[1]))
    out = dict(train=[n for n in train if n not in val], val=val, test=[n for n in names() if n.startswith("test")],
               train_2=[n for n in train if n not in other], val_2=other)  # second split: only to check that the result does not depend on the first
    twice = {f"train/{i}" for p in PAIRS for i in p[:2]}  # third split: all fields that were labelled twice are held out (pair_test.py)
    out |= dict(train_3=[n for n in train if n not in twice], val_3=[n for n in train if n in twice])
    (HERE / "split.json").write_text(json.dumps(out))
    print({k: len(v) for k, v in out.items()})

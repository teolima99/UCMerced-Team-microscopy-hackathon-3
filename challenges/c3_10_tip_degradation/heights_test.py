"""How often does heights.py stop a good scan, and how often does it notice a wrong one?   python heights_test.py   (CPU, 6 minutes)

200 labelled scans of the kit (the limits were set on them) and 100 new ones from the organisers' simulator with our own seeds (made after the limits were fixed):
5 surfaces x 5 tips x 1 and 5 nm per pixel x 0 and 90 degrees. Each scan is tried as written and changed in eight ways."""
import collections, json
import numpy as np
from gen import KIT
from evaluation import row_container
from simulator import surfaces, tips, twin
from heights import problems

WAYS = {"as written": lambda t, r: (t, r), "in metres": lambda t, r: (t * 1e-9, r * 1e-9), "in micrometres": lambda t, r: (t * 1e-3, r * 1e-3), "in angstrom": lambda t, r: (t * 10, r * 10),
        "inverted": lambda t, r: (-t, -r), "retrace mirrored": lambda t, r: (t, r[:, ::-1]), "both mirrored": lambda t, r: (t[:, ::-1], r[:, ::-1]), "trace and retrace swapped": lambda t, r: (r, t), "retrace empty": lambda t, r: (t, r * 0)}


def kit():
    for split in ("train", "val"):
        for e in json.load(open(f"{KIT}/data/gated/{split}/manifest.json")):
            z = np.empty((2, 1024, 1024), np.float32)
            with row_container.open_rows(f"{KIT}/data/gated/{split}/{e['file']}", e) as rows:
                for _ in range(1024):
                    y, z[0, y], z[1, y] = rows.next_line(); rows.submit(y, (0.0, [1, 0, 0, 0, 0]))
            yield z


def new():
    k = 0
    for kind in ("grating", "linear_fibers", "beads", "bacteria", "pores"):
        for damage in tips.CLASSES:
            for pitch in (1.0, 5.0):
                k += 1; z = surfaces.generate_surface(kind, seed=410000 + k, pixel_size_nm=pitch); s, _ = tips.sample_tip_schedule(damage, seed=420000 + k, pixel_size_nm=pitch)
                for angle in (0, 90):
                    q = twin.simulate_scan(z, s, pixel_size_nm=pitch, confounders=twin.sample_confounders(430000 + k), seed=440000 + k, scan_angle_deg=angle); yield q["height_trace"], q["height_retrace"]


if __name__ == "__main__":
    for name, scans in (("kit", kit), ("new", new)):
        n, stopped = 0, collections.Counter()
        for t, r in scans():
            n += 1
            for way, change in WAYS.items(): stopped[way] += bool(problems(*change(t, r)))
        print(f"{name}: {n} scans; stopped:", ", ".join(f"{w} {stopped[w]}" for w in WAYS), flush=True)

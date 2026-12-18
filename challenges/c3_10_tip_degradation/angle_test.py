"""Does the detector work when the sample is turned by 90 degrees?   python angle_test.py   (CPU, 2 processes, 4 minutes)

20 new surfaces from the organisers' simulator (our seeds), each scanned at 0 and at 90 degrees with the same tip history. Prints onset, alarm, class, highest probability."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from gen import KIT  # noqa: F401  (puts the kit on the path)
from simulator import surfaces, tips, twin

TAU = float(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tau.txt")).read())


def job(q):
    from detector import TipDetector
    kind, damage, pitch, angle, k = q; z = surfaces.generate_surface(kind, seed=9000 + k, pixel_size_nm=pitch); s, m = tips.sample_tip_schedule(damage, seed=7000 + k, pixel_size_nm=pitch)
    a = twin.simulate_scan(z, s, pixel_size_nm=pitch, confounders=twin.sample_confounders(5000 + k), seed=3000 + k, scan_angle_deg=angle); d, p = TipDetector(dict(pixel_size_nm=pitch)), []
    for y in range(1024): x, c = d.step(y, a["height_trace"][y], a["height_retrace"][y]); p.append(x)
    h = np.flatnonzero(np.array(p) >= TAU); return *q, m["onset_line"], int(h[0]) if h.size else -1, int(1 + np.argmax(c[1:])) if h.size else 0, round(max(p), 3)


if __name__ == "__main__":
    J, k = [], 0
    for kind in ("grating", "linear_fibers", "beads", "bacteria", "pores"):
        for damage in ("clean", "abrupt_fracture", "double_tip", "debris_pickup"):
            k += 1; J += [(kind, damage, 5.0 if k % 2 else 1.0, angle, k) for angle in (0, 90)]
    with ProcessPoolExecutor(2) as pool: R = list(pool.map(job, J))
    for r in R: print(*r)
    for angle in (0, 90):
        q = [r for r in R if r[3] == angle]; bad = [r for r in q if r[1] != "clean"]
        print(f"{angle} degrees: {sum(r[6] < 0 for r in bad)} of {len(bad)} damaged scans without an alarm, {sum(r[6] >= 0 for r in q if r[1] == 'clean')} of {len(q) - len(bad)} clean ones with a false alarm")

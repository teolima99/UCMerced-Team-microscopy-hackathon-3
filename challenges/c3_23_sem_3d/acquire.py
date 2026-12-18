"""Record the focus stack of one S2 task with the kit's microscope and save it: option B, the harness, or option A, the twin.

    python acquire.py S2-a 101          # our stack
    python acquire.py S2-a 101 kit      # the stack of the kit's example notebook, for the baseline
    python acquire.py S2-a 101 plain    # our stack, the kit's renderer untouched (slower)
    python acquire.py S2-a 101 A        # our stack on option A (started and stopped here; PORT=8523); with kit: the example's stack

Only SmartSEM calls drive the run. What the scorer needs (truth of the last frame, probe, clock) is saved under names that start with
`truth_` or `probe_`; `surface.py` never reads them.
"""
import contextlib
import os
import sys
import tempfile

import numpy as np
from acquire3d import neutral, twin_server
from kit import OUT
from scipy.ndimage import gaussian_filter
from mlm3.sem import grab, last_truth, open_session
from mlm3.sem.score import S2_TASKS

# heights (um above the stub) at which the full frames are focused; the spacing follows the depth of field (4, 2, 36, 14 um)
PLAN = {"S2-a": [7.0, 3.6, 0.2], "S2-b": [7.0, 5.3, 3.6, 1.9, 0.2],
        "S2-c": list(np.arange(72, -20, -7.0)), "S2-d": list(np.arange(72, -20, -4.0))}
RATE = {"tin_balls": 2, "paper": 4}                           # 0.2 and 0.8 us per pixel: 0.8 and 2.9 s per full frame


def ground_sharpness(img):
    """Sharpness of the typical place in the image: the median over tiles, so that a few large balls do not count."""
    f = img.astype(float)
    b = (gaussian_filter(f, 0.8) - gaussian_filter(f, 2.0)) ** 2
    h, w = (s // 32 * 32 for s in b.shape)
    return np.median(b[:h, :w].reshape(h // 32, 32, w // 32, 32).mean((1, 3)))


def focus_on_ground(twin, wd, shoot):
    """WD at which the flat ground is sharpest: coarse sweep, then a fine one; the peak is the centre of a fitted bell curve."""
    for span, n in ((12e-6, 9), (3e-6, 5)):
        z = np.linspace(-span, span, n)
        s = []
        for d in z:
            twin.Set("AP_WD", wd + d)
            s.append(ground_sharpness(shoot()))
        s = np.array(s)
        base = s.min() * 0.98
        k = np.clip(np.argmax(s), 2, n - 3)
        c = np.polyfit(z[k - 2:k + 3] * 1e6, np.log(s[k - 2:k + 3] - base + 1e-9 * s.max()), 2,
                       w=s[k - 2:k + 3] - base)
        wd = wd + (np.clip(-c[1] / (2 * c[0]), -span * 1e6, span * 1e6) * 1e-6 if c[0] < 0 else z[k])
    return wd


def stigmate(twin, shoot):
    """Option A only: there the astigmatism left at the start alone makes the beam wider than the 15 nm of S2-b. Sharpest of 7 values per stigmator."""
    for half in (3.0, 1.0):
        for name in ("AP_STIG_X", "AP_STIG_Y"):
            x, q = twin.Get(name)[1] + np.linspace(-half, half, 7), []
            for v in x:
                twin.Set(name, float(v))
                q.append(ground_sharpness(shoot()))
            k = int(np.clip(np.argmax(q), 1, 5))
            a, b, c = q[k - 1:k + 2]
            twin.Set(name, float(x[k] + (x[1] - x[0]) * 0.5 * np.clip((a - c) / (a - 2 * b + c), -1, 1)))


def centre_stigmators(twin, shoot, pixel_nm, d=2.0, k=1.5):
    """Option A only: an off-centre stigmator also moves the image when it is used, which the truth map follows only since EDMORE PR 13. The motion between two
    images with both stigmators d % lower and higher gives the error; k: nm of motion per % and per % of error (calibrated for challenge 3.24)."""
    names, im = ("AP_STIG_X", "AP_STIG_Y"), []
    now = [twin.Get(n)[1] for n in names]
    for e in (-d, d):
        for n, v in zip(names, now):
            twin.Set(n, float(v + e))
        f = shoot().astype(float)
        im.append(np.fft.fft2((f - f.mean()) * np.outer(np.hanning(f.shape[0]), np.hanning(f.shape[1]))))
    c = im[1] * np.conj(im[0])
    q2 = np.add.outer(np.fft.fftfreq(c.shape[0]) ** 2, np.fft.fftfreq(c.shape[1]) ** 2)
    c = np.fft.ifft2(c / (np.abs(c) + 1e-9) * np.exp(-q2 / 0.12 ** 2)).real
    i, j = np.unravel_index(c.argmax(), c.shape)
    move = np.array([(j + c.shape[1] // 2) % c.shape[1] - c.shape[1] // 2, -((i + c.shape[0] // 2) % c.shape[0] - c.shape[0] // 2)]) * pixel_nm
    for n, m in zip(("AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y"), move):
        twin.Set(n, float(twin.Get(n)[1] - m / (2 * d * k)))
    for n, v in zip(names, now):
        twin.Set(n, float(v))


def render_once(specimen):
    """To save computing time: the kit draws the specimen again for every frame of a stack; here it is drawn once with a fixed margin and cropped.
    The probe, the focus, the drift, the noise and the clock of every frame stay the kit's. NOT identical to the kit: its drawing depends a
    little on the width of the margin (check_cache.py), so the final results are recorded with `plain`, the kit untouched."""
    draw, seen, m = specimen.render, {}, 64

    def render(xc, yc, f, nx, ny, *a, **k):
        w, h = (int(np.ceil(n / 256)) * 256 + 2 * m for n in (nx, ny))
        key = (xc, yc, f, w, h, a, tuple(sorted(k.items())), specimen.kv, specimen.detail_nm)
        if key not in seen:
            seen.clear()
            seen[key] = draw(xc, yc, f, w, h, *a, **k)
        i, j = (h - ny) // 2, (w - nx) // 2
        cut = lambda v: v[i:i + ny, j:j + nx] if np.shape(v)[:2] == (h, w) else v
        out = {}
        for n, v in seen[key].items():
            out[n] = [cut(q) for q in v] if isinstance(v, (list, tuple)) else cut(np.asarray(v)) if np.ndim(v) else v
        return out
    specimen.render = render


def kit_plan(task):
    """The example notebook: its height range, one frame every half depth of field (4, 2, 36, 14 um), scan rate 5, no search for the ground."""
    (lo, hi), step = {"S2-a": ((-2, 12), 2.0), "S2-b": ((-2, 12), 1.0), "S2-c": ((-12, 72), 18.0), "S2-d": ((-12, 72), 7.0)}[task]
    return np.arange(hi, lo - 1e-9, -step)


def record(s, task, kit=False):
    """The focus stack of an open session: frames, their WD, WD of the ground, the frame with twice the field, pixel size."""
    full = s.backend != "harness"
    if full:                                                    # the twin starts with a 7 um aperture, which scores 0, and old stigmator values
        s.twin.Set("DP_APERTURE", 0)
        neutral(s.twin)
    twin, T = s.twin, S2_TASKS[task]
    tmp = tempfile.mktemp(suffix=".tif")
    shoot = lambda: grab(twin, tmp)
    twin.Set("AP_MAG", T["mag"])
    twin.Execute("CMD_SCANRATE%d" % RATE[T["specimen"]])
    wd0 = float(twin.Get("AP_WD")[1])
    if kit:
        twin.Execute("CMD_SCANRATE5")
    elif T["specimen"] == "tin_balls":
        twin.Set("DP_IMAGE_STORE", "1024 * 768")
        wd0 = focus_on_ground(twin, wd0, shoot)
        for _ in range(2 if full and task == "S2-b" else 0):                  # S2-a (25 nm) did not need it on practice seed 3
            twin.Set("AP_WD", wd0)
            stigmate(twin, shoot)
            twin.Set("AP_MAG", 200000.0)                        # a finer pixel, to see a motion of a few nm
            centre_stigmators(twin, shoot, twin.Get("AP_PIXEL_SIZE")[1] * 1e9)
            twin.Set("AP_MAG", T["mag"])
            wd0 = focus_on_ground(twin, wd0, shoot)
    twin.Set("DP_IMAGE_STORE", "2048 * 1536")
    wds, frames, wide = [], [], np.zeros((1, 1), np.uint8)
    if T["specimen"] == "tin_balls" and not kit:               # one frame with twice the field: large balls cut by the border are whole here
        twin.Set("AP_WD", wd0 - 3e-6)
        twin.Set("AP_MAG", T["mag"] / 2)
        wide = shoot()
        twin.Set("AP_MAG", T["mag"])
    for h in (kit_plan(task) if kit else PLAN[task]):
        twin.Set("AP_WD", wd0 - h * 1e-6)
        wds.append(float(twin.Get("AP_WD")[1]))
        frames.append(shoot())
    print(task, s.seed, "recorded, clock %.1f s" % s.clock_s, flush=True)
    return np.array(frames), np.array(wds), wd0, wide, twin.Get("AP_PIXEL_SIZE")[1] * 1e6


def run(task, seed, kit=False, plain=False, full=False):
    s = open_session(task, seed, port=int(os.environ.get("PORT", 8523))) if full else open_session(task, seed, prefer="harness")
    if (s.backend == "harness") == full:
        raise RuntimeError("wrong backend: " + s.backend)
    if not plain and not full:
        render_once(s.sem.specimen)
    frames, wds, wd0, wide, px = record(s, task, kit)
    twin = s.twin
    L = last_truth(twin, ("wd_true_m",))
    z = np.concatenate([np.arange(0, 3, 0.25), np.arange(3, 24, 1), np.arange(24, 121, 8)]) * 1e-6    # slow call: few points
    z = np.concatenate([-z[:0:-1], z])
    np.savez_compressed(
        OUT / f"{'kit_' if kit else ''}{'plain_' if plain else 'A_' if full else ''}{task}_{seed}.npz", task=task, seed=seed, backend=s.backend, stack=frames, wide=wide, wd_m=wds, wd_ground_m=wd0, pixel_um=px,
        clock_s=s.clock_s, aperture_m=twin.Get("AP_APERTURESIZE")[1], truth_wd_m=L["wd_true_m"], truth_offset_m=L.get("wd_offset_m", 0.0),
        probe_z_m=z, probe_d50_m=twin.TwinProbe(list(z))["d50_m"])
    h = (wd0 + L.get("wd_offset_m", 0.0) - L["wd_true_m"]) * 1e6           # truth, printed for practice only
    print(task, seed, "clock %.1f s, frames %d, ground found at height %.2f um" % (s.clock_s, len(wds), -np.median(h)), flush=True)


if __name__ == "__main__":
    with twin_server(int(os.environ.get("PORT", 8523))) if "A" in sys.argv[3:] else contextlib.nullcontext():
        run(sys.argv[1], int(sys.argv[2]), "kit" in sys.argv[3:], "plain" in sys.argv[3:], "A" in sys.argv[3:])

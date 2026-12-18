"""Height map, WD map and all-in-focus image from a saved focus stack, and the kit's score.

    python surface.py baseline S2-a 3 4      # the example notebook's focus stack
    python surface.py ours S2-a 3 4
    python surface.py flat S2-a 101 plain          # one height for the whole field: what a score is worth without any 3-D
    python surface.py focus_only S2-a 101 plain    # our best per-pixel focus rule, with no shape assumed
    python surface.py ours S2-a 101 plain    # stacks recorded with the kit's renderer untouched
"""
import json
import sys

import numpy as np
from balls import find_balls, register, spheres_height
from fibres import WIDTH, evidence, fibre_height, peak
from kit import OUT, Replay
from scipy.ndimage import laplace, median_filter, uniform_filter
from mlm3.sem.score import score_s2


def baseline(stack, wd, ground_m, task, px, wide):
    """The kit's example: the sharpest frame per pixel, smoothed; the height is the height of that frame."""
    f = stack.astype(np.float32)
    sharp = np.array([uniform_filter(laplace(uniform_filter(a, 2)) ** 2, 25) / (uniform_filter(a, 25) + 1) for a in f])
    k = median_filter(np.argmax(sharp, 0).astype(np.uint8), 15)
    return (ground_m - wd[k]) * 1e6, wd[k], np.take_along_axis(stack, k[None].astype(int), 0)[0]


def kit_rule_on_our_frames(*a):
    """Fairness check: how much of the gain comes from the frames and how much from the method."""
    return baseline(*a)


def flat(stack, wd, ground_m, task, px, wide):
    """No 3-D at all: one height everywhere, the single sharpest frame of the stack as the image."""
    k = int(np.argmax([(laplace(uniform_filter(a.astype(np.float32), 2)) ** 2).mean() for a in stack]))
    return np.zeros(stack.shape[1:]), np.full(stack.shape[1:], wd[k]), stack[k]


def focus_only(stack, wd, ground_m, task, px, wide):
    """A stronger focus rule than the kit's: noise-free detail energy, and a bell of the known width fitted over the stack. No shape assumed."""
    focus = (ground_m - wd) * 1e6
    e, z = evidence(stack, focus, 8.5)
    h = peak(e, z, {"S2-a": 2.0, "S2-b": 1.2}.get(task, WIDTH[px > 0.05]))[0]
    k = np.abs(focus[:, None, None] - h[None]).argmin(0)
    return h, wd[k], np.take_along_axis(stack, k[None], 0)[0]


def ours(stack, wd, ground_m, task, px, wide):
    focus = (ground_m - wd) * 1e6
    if task in ("S2-a", "S2-b"):
        f = register(stack, len(stack) - 1)
        h = spheres_height(find_balls(f, focus, px, wide), stack.shape[1:], px)
    else:
        f = stack
        h = fibre_height(stack, focus, px)
    k = np.abs(focus[:, None, None] - h[None]).argmin(0)       # deliver every pixel from the frame focused nearest to its height
    return h, wd[k], np.take_along_axis(f, k[None], 0)[0]


if __name__ == "__main__":
    method, task, seeds = sys.argv[1], sys.argv[2], [s for s in sys.argv[3:] if s not in ("plain", "A")]
    plain = "plain_" if "plain" in sys.argv else "A_" if "A" in sys.argv else ""          # A: stacks of option A
    for seed in seeds:
        p = OUT / f"{'kit_' if method == 'baseline' or method == 'focus_only' and task in ('S2-a', 'S2-b') else ''}{plain}{task}_{seed}.npz"
        d = np.load(p)
        h, wd, img = globals()[method](d["stack"], d["wd_m"], float(d["wd_ground_m"]), task, float(d["pixel_um"]), d["wide"])
        r = score_s2(Replay(p), h, wd * 1e3)
        r["seed"], r["method"] = int(seed), plain + method
        np.savez_compressed(OUT / f"{plain}{method}_{task}_{seed}.npz", height_um=h.astype(np.float32), wd_m=wd, image=img.astype(np.uint8))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        with open(OUT / "scores.jsonl", "a") as fh:
            fh.write(json.dumps(r) + "\n")

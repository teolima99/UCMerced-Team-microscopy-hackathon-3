"""Scenes: the kit's own simulator, and a second one that breaks its assumptions one at a time."""
import os, pathlib, sys
import numpy as np
from scipy.ndimage import gaussian_filter, shift

KIT = pathlib.Path(os.environ.get("HOLO_KIT", pathlib.Path(__file__).resolve().parents[2] / "data/3.20/kit"))
sys.path.insert(0, str(KIT / "src"))
from holo_challenge.synthetic import simulate      # noqa: E402

KIT_CONDITIONS = [(2, 0.35), (5, 0.35), (15, 0.35), (50, 0.35), (15, 0.0), (50, 0.04)]
BASE = {"validation": 100, "test": 10000}          # the kit's first seeds


def scene_list(split, repeats, extra):
    """(group, condition, seed, counts, visibility). Repeat 0 is the kit's own six scenes; 'random' has other doses and contrasts."""
    b, out = BASE[split], []
    for r in range(repeats):
        for i, (c, v) in enumerate(KIT_CONDITIONS):
            out.append(("kit", i, b + 6 * r + i, c, v))
    rng = np.random.default_rng(b)
    for k in range(extra):
        out.append(("random", -1, b + 6 * repeats + k, float(np.exp(rng.uniform(np.log(2), np.log(100)))), float(rng.uniform(0, 0.5))))
    return out


STRESS = ["none", "fringe_jumps", "noisy_detector", "reference_drifts", "specimen_drifts", "reference_tilt", "sharp_object"]


def stress(kind, seed, counts=50.0, visibility=0.35, pairs=16, size=128):
    """Truth is the phase difference in the FIRST object frame, with a perfect reference."""
    rng = np.random.default_rng([seed, 77])
    _, _, phase = simulate(seed, counts=counts, visibility=visibility, pairs=1)
    y, x = np.indices((size, size)) / size
    back = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    if kind == "sharp_object":                     # a particle with a 1 rad step, cut by the edge of the right rectangle
        phase = phase + 1.0 * (np.hypot((x - 0.64) * size, (y - 0.5) * size) < 12)
    obj, ref = [], []
    for k in range(pairs):
        u = k / (pairs - 1)
        po, pr, jo, jr = phase, back, 0.0, 0.0
        if kind == "fringe_jumps":
            jo, jr = rng.uniform(-np.pi, np.pi, 2)
        if kind == "reference_drifts":             # a slope that grows: 0.12 rad between the rectangles at the last frame
            pr = back + 0.12 * u * 2 * (x - 0.5)
        if kind == "reference_tilt":               # the same slope in every frame: 0.06 rad between the rectangles
            pr = back + 0.06 * 2 * (x - 0.5)
        if kind == "specimen_drifts":              # 12 pixels in 16 frames
            po = shift(phase, (0, 12 * u), order=1, mode="grid-wrap")
        car = 2 * np.pi * 28 * x
        for lst, p in ((obj, back + po + jo), (ref, pr + jr)):
            mean = counts * (1 + visibility * np.cos(car + p))
            if kind == "noisy_detector":           # each recorded unit carries 3 counts and spreads to its neighbours
                lst.append(gaussian_filter(3.0 * rng.poisson(mean / 3.0), 0.6, mode="wrap"))
            else:
                lst.append(rng.poisson(mean))
    return np.array(obj, np.float32), np.array(ref, np.float32), phase

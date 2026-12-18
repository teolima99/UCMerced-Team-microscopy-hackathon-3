"""Floor of the comparison: smooth, then one Otsu threshold per image (no training). Width of the smoothing chosen on the training images."""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
from data import load, split
from metrics import image_row, summary


def segment(x, width):
    s = gaussian_filter(x.astype(float), width)
    return (s > threshold_otsu(s)).astype(np.uint8)


def score(ids, width):
    return summary([image_row(segment(x, width), y) for x, y in map(load, ids)])


if __name__ == "__main__":
    best = max((1, 2, 3, 4, 6), key=lambda w: score(split("train")[::4], w)["mIoU"])
    for part in sys.argv[1:] or ["val"]:
        print(part, "width", best, {k: round(float(v), 3) for k, v in score(split(part), best).items()})

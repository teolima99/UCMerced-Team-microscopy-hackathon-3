"""Image-mask pairs of Zenodo 11224127 as arrays: uint8 image and mask (0 ferrite, 1 martensite, 255 ignore = damage and unlabelled)."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "1.21" / "pairs"
COLOURS = {(62, 38, 168): 0, (20, 190, 184): 1}  # damage is (249, 251, 21): no phase, ignored


def decode(rgb):
    mask = np.full(rgb.shape[:2], 255, np.uint8)
    for colour, label in COLOURS.items():
        mask[(rgb == colour).all(-1)] = label
    return mask


def load(name):
    """name: 'train/12' or 'test/27' (folder of the authors, file number). Sizes differ by one pixel: crop to the common part."""
    part, number = name.split("/")
    folder = DATA / {"train": "training", "test": "testing"}[part]
    x = np.array(Image.open(folder / "input" / f"{number}.png").convert("L"))
    y = decode(np.array(Image.open(folder / "output" / f"{number}.png").convert("RGB")))
    return x[:512, :512], y[:512, :512]


def names():
    out = []
    for part, folder in (("train", "training"), ("test", "testing")):
        out += [f"{part}/{n}" for n in sorted(int(p.stem) for p in (DATA / folder / "input").glob("*.png"))]
    return out


def split(which):
    return json.loads((HERE / "split.json").read_text())[which]

"""Data of challenge 1.20: 1000 simulated images of In2Se3 with the true column positions. Split by image: 700 development, 150 validation, 150 TEST."""
import csv, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; D = ROOT / "data/1.20/set/datasets_In2Se3/N1000_clean10_low0_high90"; PX = 9.9172      # pm per pixel
SITES = ("In", "Se_outer", "Se_center"); _m = _l = None


def split(): o = np.random.default_rng(0).permutation(1000); return sorted(o[:700].tolist()), sorted(o[700:850].tolist()), sorted(o[850:].tolist())


def meta():
    global _m
    if _m is None: _m = list(csv.DictReader(open(D / "meta.csv")))
    return _m


def labels(i):
    """x, y (pixels), site index, column id in the undistorted crystal."""
    global _l
    if _l is None:
        _l = {}
        for r in csv.DictReader(open(D / "labels.csv")): _l.setdefault(int(r["image_id"]), []).append((float(r["x_px"]), float(r["y_px"]), SITES.index(r["site"]), int(r["src_col_id"]), int(r["layer"][1:])))
    return np.array(_l[i])


def image(i):
    from PIL import Image
    return np.array(Image.open(D / meta()[i]["file"]), np.float64)

"""Shared: where the organisers' kit is, and how to load its photos. Set RAINBOT_KIT to the cloned repository."""
import importlib.util
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.environ.get("RAINBOT_KIT", os.path.join(HERE, "..", "..", "data", "c3_04_rainbot", "repo"))
DATA = os.path.join(KIT, "data")
sys.path.insert(0, KIT)
import scoring  # noqa: E402  (the organisers' scoring code, not copied here)

INDEX = json.load(open(os.path.join(DATA, "index.json"), encoding="utf-8"))
PHOTOS = sorted(INDEX["photos"], key=lambda p: (p["set"], p["time"], p["file"]))
WELLS = scoring.WELLS


def photo(p):
    return np.asarray(Image.open(os.path.join(DATA, p["file"])).convert("RGB"))


def our_filter():
    spec = importlib.util.spec_from_file_location("filter", os.path.join(HERE, "submission", "filter.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

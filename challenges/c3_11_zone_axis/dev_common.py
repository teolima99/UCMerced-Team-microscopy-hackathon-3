"""Development helpers (practice only): connect to the twin, prepare a seeded specimen, read the ground truth.
Nothing in solution.py imports this file."""
import json, math, os, sys, time
import numpy as np

KIT = os.environ.get("MLM3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ext/MLM3_Challenges"))
sys.path.insert(0, KIT)
os.environ.setdefault("EDMORE", os.path.join(KIT, "../EDMORE"))
PORT = int(os.environ.get("TWIN_PORT", 7611))
from mlm3 import zone_axis as za  # noqa: E402


def start(sample=za.DEMO_SAMPLE, seed=11, lod="meso", prepare=True):
    m = za.connect(port=PORT)
    cfg = m.service.autoscript.server.configuration
    cfg.get_value("twin.lod=" + lod)
    if prepare:                                   # a fresh holder: stage Z at 0 (the test does not reset it)
        from autoscript_tem_microscope_client.structures import StagePosition
        m.specimen.stage.absolute_move(StagePosition(z=0.0))
    t0 = za.prepare(m, sample, seed) if prepare else None
    return m, cfg, t0


def truth(cfg):
    return json.loads(cfg.get_value("twin.mtruth")).get("last") or {}


def metrics(cfg):
    return json.loads(cfg.get_value("twin.metrics"))


def camlog(cfg):
    return json.loads(cfg.get_value("twin.camlog"))["frames"]

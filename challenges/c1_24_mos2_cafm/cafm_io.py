"""Read the Asylum .ibw files of one data set: channels in physical units plus the settings that matter."""
from pathlib import Path
import numpy as np
from igor2 import binarywave

CH = {"HeightTrace": "h_t", "HeightRetrace": "h_r", "DeflectionTrace": "d_t", "DeflectionRetrace": "d_r",
      "ZSensorTrace": "z_t", "ZSensorRetrace": "z_r", "CurrentTrace": "i_t", "CurrentRetrace": "i_r"}
KEYS = ["ScanSize", "ScanRate", "XOffset", "YOffset", "ScanAngle", "SurfaceVoltage", "TipVoltage", "OrcaGain", "OrcaOffset",
        "DeflectionSetpointNewtons", "DeflectionSetpointVolts", "SpringConstant", "InvOLS", "ScanDown", "ScanPoints", "Seconds", "IntegralGain"]


def read(path):
    """Return (dict of 256 x 256 arrays, dict of settings). Arrays are [slow line, fast pixel]."""
    wave = binarywave.load(str(path))["wave"]
    note = {}
    for line in wave["note"].decode("latin-1").replace("\r", "\n").split("\n"):
        key, _, value = line.partition(":")
        note.setdefault(key.strip(), value.strip())
    meta = {"file": Path(path).name}
    for k in KEYS:
        try:
            meta[k] = float(note[k])
        except (KeyError, ValueError):
            meta[k] = float("nan")
    labels = [x.decode() for x in wave["labels"][2] if x]
    data = wave["wData"].astype(np.float32)
    return {CH[n]: data[:, :, i].T for i, n in enumerate(labels)}, meta


def read_set(root, number):
    """All scans of one data set in the order of acquisition. Currents are converted to nA, heights to nm."""
    files = sorted((Path(root) / f"Dataset {number}").rglob("*.ibw"))
    stacks, metas = {}, []
    for f in files:
        ch, meta = read(f)
        metas.append(meta)
        for k, v in ch.items():
            stacks.setdefault(k, []).append(v * 1e9)
    return {k: np.stack(v) for k, v in stacks.items()}, metas

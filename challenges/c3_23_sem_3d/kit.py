"""Access to the organisers' kit, and a replay session so that their scorer can be called again on a saved run."""
import base64
import io
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(os.environ.get("MIC_ROOT", Path(__file__).resolve().parents[2]))      # holds ext/ (the kits) and outputs/
if (ROOT / "ext/EDMORE").is_dir():                              # otherwise the kit looks for it by itself
    os.environ.setdefault("EDMORE", str(ROOT / "ext/EDMORE"))
sys.path.insert(0, str(ROOT / "ext/MLM3_Challenges"))
OUT = ROOT / "outputs/c3_23"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402


class Replay:
    """Looks like a kit Session for `score_s2`: the truth of the last grabbed frame, the probe and the clock, all saved."""

    def __init__(self, path):
        d = np.load(path)
        self.task, self.seed, self.backend = str(d["task"]), int(d["seed"]), (str(d["backend"]) if "backend" in d else "harness") + " (replayed)"
        self.clock_s, self._d, self.twin = float(d["clock_s"]), d, self

    def TwinLastTruth(self, fields=None):
        b = io.BytesIO()
        np.savez(b, wd_true_m=self._d["truth_wd_m"])
        return {"wd_offset_m": float(self._d["truth_offset_m"]), "npz_b64": base64.b64encode(b.getvalue()).decode()}

    def TwinProbe(self, z):
        return {"d50_m": np.interp(z, self._d["probe_z_m"], self._d["probe_d50_m"])}

    def Get(self, name, _=0):
        return 0, {"AP_APERTURESIZE": float(self._d["aperture_m"])}[name]

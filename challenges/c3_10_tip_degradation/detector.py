"""Detector for challenge 3.10 in the organisers' protocol: detector:TipDetector. Runs on a CPU, one line at a time.

Weights: every net*.pt next to this file (one in the submitted version; with several their opinions are averaged). Needs numpy and torch;
finalize() also needs the kit's code folder on PYTHONPATH."""
import glob, os
import numpy as np
import torch
from net import Net, Stream

torch.set_num_threads(1)                      # repeatable to the last bit, and scans can run in parallel
HERE = os.path.dirname(os.path.abspath(__file__))
_NETS = []


def nets():
    if not _NETS:
        for f in sorted(glob.glob(os.path.join(os.environ.get("TIP_WEIGHTS", HERE), "net*.pt"))):
            n = Net().eval(); n.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)); _NETS.append(n)
        if not _NETS:
            raise FileNotFoundError("no net*.pt")
    return _NETS


class TipDetector:
    def __init__(self, info):
        self.pitch, self.r0 = float(info["pixel_size_nm"]), float(info.get("nominal_R0_nm", 2.0))
        self.s = [Stream(n, self.pitch) for n in nets()]
        self.trace, self.retrace, self.p, self.r, self.c = [], [], [], [], None

    def step(self, y, row_trace, row_retrace):
        a, b = np.array(row_trace, np.float32), np.array(row_retrace, np.float32)
        self.trace.append(a); self.retrace.append(b)
        o = torch.stack([s.step(torch.from_numpy(a), torch.from_numpy(b)) for s in self.s]).double()
        p = float(torch.sigmoid(o[:, 0]).mean())
        self.c = o[:, 1:5].softmax(1).mean(0).numpy()
        self.p.append(p); self.r.append(max(float(o[:, 5].mean()) * 10, self.r0))
        q = np.concatenate([[1 - p], p * self.c])
        return p, q / q.sum()

    def finalize(self):
        """After the scan: radius of every line, and the surface with the tip's width taken out (blunting and fracture only:
        the shape of a double tip or of debris is not reconstructed, there the levelled image is returned)."""
        from evaluation.baseline import erode_rows, level_image
        p, r = np.array(self.p), np.array(self.r)
        radius = np.where(p >= .5, r, self.r0)
        z = level_image(np.array(self.trace), np.array(self.retrace))
        tip = np.full(len(p), self.r0)
        if p[-1] >= .5 and int(np.argmax(self.c)) in (0, 1):
            tip = self.r0 * 1.15 ** np.round(np.log(np.maximum(radius, self.r0) / self.r0) / np.log(1.15))
        depth = min(12.0, float(np.ptp(z)))
        s = erode_rows(z, tip, self.pitch, depth) if depth > 0 else z
        return {"tip_radius_per_line": radius.astype(np.float32), "surface": s.astype(np.float32)}

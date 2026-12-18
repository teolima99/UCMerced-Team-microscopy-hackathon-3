"""How much of the height error of task 1 is the shape of the tip alone?   python tip_share.py (table from results/tip_share.json) | python tip_share.py collect DIR (the scans of scan_again.py)
The true surface of each line, widened by a sphere of 25 nm on a cone of 20 degrees (the twin's standard tip, hard contact, along the line only), is scored like the scan. No feedback, no force."""
import json, pathlib, sys
import numpy as np
from control import OUT
from score import plane_rms
F = OUT / "tip_share.json"; NEW = (8, 9, 10, 11, 12, 13, 14, 26, 27, 28)


def widen(T, dx, R=25., cone=np.radians(20), n=60):
    """T: lines x points, nm; dx: nm per point. The tip centred at each point touches where surface minus tip is highest."""
    o = np.arange(-n, n + 1); x = abs(o * dx); c = R * np.cos(cone); h = np.where(x <= c, R - np.sqrt(np.maximum(R * R - x * x, 0)), R - R * np.sin(cone) + (x - c) / np.tan(cone)); P = np.pad(T, ((0, 0), (n, n)), mode="reflect")
    return np.max([P[:, n + k:n + k + T.shape[1]] - h[i] for i, k in enumerate(o)], 0)


def collect(folder):
    R = {}
    for k in NEW: d = np.load(pathlib.Path(folder) / f"AC240_{k}_fixed.npz"); H, T = d["Height"] * 1e9, d["Truth"] * 1e9; dx = 1000. / H.shape[-1]; R[k] = dict(error=float(np.mean([plane_rms(H[:, i] - T[:, i]) for i in (0, 1)])), tip_alone=float(np.mean([plane_rms(widen(T[:, i], dx) - T[:, i]) for i in (0, 1)])))
    json.dump(R, open(F, "w"), indent=0)


def report():
    R = json.load(open(F)); s = [100 * r["tip_alone"] / r["error"] for r in R.values()]
    for (k, r), q in zip(R.items(), s): print(f"sample {k}: height error {r['error']:.2f} nm, tip shape alone {r['tip_alone']:.2f} nm ({q:.0f} %)")
    print(f"median {np.median(s):.0f} % [{min(s):.0f}, {max(s):.0f}]")


if __name__ == "__main__": collect(sys.argv[2]) if sys.argv[1:2] == ["collect"] else report()

"""Turn the organisers' GIFs back into height (nm), PFM amplitude (pm) and phase (deg) arrays.

The raw .ibw files are on Zenodo; here we use the three rendered GIFs and the metadata table of the challenge repository.
Each panel is a colour-mapped image: every pixel is matched to the nearest colour of the known colour map.
Usage: python decode.py FOLDER_WITH_GIFS OUT.npz
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

# the three axes of the organisers' figure (pixels, inside the black frame), measured on the GIFs
ROWS = slice(77, 325)
COLS = {"height": slice(61, 309), "amplitude": slice(415, 663), "phase": slice(769, 1018)}
MAPS = {"height": "afmhot", "amplitude": "viridis", "phase": "twilight_shifted"}
# colour limits printed by the colour bars; height and amplitude limits are read by eye (about 2 %)
AMP_LIM = {"CC": (1.3, 40.5), "DD": (1.8, 39.8), "HH": (1.9, 14.9)}


def decode(folder):
    folder = Path(folder)
    meta = pd.read_csv(folder / "pfm_series_metadata.csv")
    out = {}
    for s in ("CC", "DD", "HH"):
        gif = Image.open(folder / f"PZT_{s}_series.gif")
        frames = []
        for i in range(gif.n_frames):
            gif.seek(i)
            frames.append(np.asarray(gif.convert("RGB")))
        rgb = np.stack(frames)
        for role, cols in COLS.items():
            table = (matplotlib.colormaps[MAPS[role]](np.linspace(0, 1, 510))[:, :3] * 255)
            panel = rgb[:, ROWS, cols][:, ::-1, :248]          # row 0 = bottom of the image (y = 0)
            dist, idx = cKDTree(table).query(panel.reshape(-1, 3).astype(float))
            val = idx.reshape(panel.shape[:3]) / 509.0
            print(f"{s} {role:9s} {panel.shape[:3]} colour error: median {np.median(dist):.1f}, 99 % {np.percentile(dist, 99):.1f} (of 255)")
            if role == "phase":
                val = -90 + 360 * val
            elif role == "amplitude":
                val = AMP_LIM[s][0] + val * (AMP_LIM[s][1] - AMP_LIM[s][0])
            out[f"{s}_{role}"] = val.astype(np.float32)
        m = meta[meta.series == s]
        out[f"{s}_bias"] = m.TipVoltage.to_numpy(float)
        out[f"{s}_time"] = m.t_meas_s.to_numpy(float)
    return out


if __name__ == "__main__":
    np.savez_compressed(sys.argv[2], **decode(sys.argv[1]))

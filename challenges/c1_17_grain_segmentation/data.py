"""Read the Park Systems TIFF files: physical values, scan size, and the nine fields of view."""
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / "ext/Machine-Learning-for-Microscopy-Hackathon-3"
FILMS = ["HfO2", "HZO", "ZrO2"]
CHANNELS = {"height": "Z Height", "amplitude": "Aux4 In", "phase": "Aux5 In", "potential": "KPFM"}


def read(path):
    """Return the image in physical units (nm for height, V for the rest) and the header values used here.
    The visible 8-bit picture is only a preview; tag 50434 holds the 32-bit data and tag 50435 the header."""
    tags = Image.open(path).tag_v2
    b = tags[50435]
    nx, ny = struct.unpack_from("<ii", b, 4 + 64 + 16 + 8 + 8)
    xreal, yreal, xoff, yoff = struct.unpack_from("<4d", b, 4 + 64 + 16 + 8 + 8 + 8 + 8 + 4 + 8 + 12)
    p = 4 + 64 + 16 + 8 + 8 + 8 + 8 + 4 + 8 + 12 + 6 * 8 + 16 + 16
    gain = struct.unpack_from("<d", b, p)[0]
    unit = b[p + 24:p + 40].decode("utf-16le").split("\0")[0]
    z = np.frombuffer(tags[50434], "<f4").reshape(ny, nx).astype(float) * gain
    if unit == "um":
        z = z * 1000
    return z, dict(nm_per_px=xreal * 1000 / nx, unit=unit, offset_um=(xoff, yoff), time=tags.get(306))


def flatten(z):
    """Median of differences between lines (slow drift), then a plane."""
    z = z - np.median(z, axis=1, keepdims=True)
    y, x = np.mgrid[:z.shape[0], :z.shape[1]]
    A = np.c_[x.ravel(), y.ravel(), np.ones(z.size)]
    return z - (A @ np.linalg.lstsq(A, z.ravel(), rcond=None)[0]).reshape(z.shape)


def load_all():
    """{(film, position): {channel: image}}; nm per pixel is the same for all files."""
    out = {}
    for film in FILMS:
        for pos in (1, 2, 3):
            folder = next(ROOT.glob(f"2026*/Hackathon/{film}/Position {pos}/SDM"))
            ims = {}
            for ch, key in CHANNELS.items():
                f = next(folder.glob(f"*{key}*.tiff"))
                z, h = read(f)
                assert abs(h["nm_per_px"] - 1.953125) < 1e-6, (f, h)
                ims[ch] = flatten(z)
            out[film, pos] = ims
    return out


NM = 1.953125

if __name__ == "__main__":
    from scipy.stats import skew
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load_all()
    chans = list(CHANNELS)
    fig, ax = plt.subplots(9, 4, figsize=(20, 45))
    for i, (k, v) in enumerate(d.items()):
        c = np.corrcoef([v[ch].ravel() for ch in chans])
        print(k, "rms", {ch: round(float(v[ch].std()), 4) for ch in chans},
              "skew", {ch: round(float(skew(v[ch].ravel())), 2) for ch in chans}, "corr with height", c[0, 1:].round(2),
              "amp-phase", c[1, 2].round(2))
        for j, ch in enumerate(chans):
            lo, hi = np.percentile(v[ch], [1, 99])
            ax[i, j].imshow(v[ch], cmap="gray", vmin=lo, vmax=hi)
            ax[i, j].set_title(f"{k} {ch}")
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=50)

"""Do the interval widths fixed on synthetic surfaces hold on the measured CoPc map? Frequency shift, first orientation, 6 functions."""
import json
import numpy as np
from surfaces import HERE
from analyse import OUT
from reconstruct import EnergyBasis

S = json.loads((HERE / "settings.json").read_text())
for T in ("8.2", "16.5"):
    for q in ("spacefill", "adaptive", "ordered", "focused chosen"):
        d = np.load(OUT / f"copc_{q.replace(' ', '_')}_{T}_c6.npz")
        X, Y, Z = np.meshgrid(d["x"], d["y"], d["z"], indexing="xy")
        F = EnergyBasis(dict(x=(0, 19.9), y=(0, 19.9), z=(0, 30)), 28520., 40., 2080., 6).frequency(np.c_[X.ravel(), Y.ravel(), Z.ravel()])
        assert np.allclose(F @ d["mu"], d["pred"].ravel())
        s = np.sqrt(np.einsum("ij,ij->i", F @ d["C"], F)).reshape(d["truth"].shape)
        e, w = np.abs(d["pred"] - d["truth"]), S["width"][q][T]["df"]
        print(T, f"{q:15s} as given {np.mean(e <= 1.96 * s):.3f}  with factor {w:.2f}: {np.mean(e <= 1.96 * w * s):.3f}")

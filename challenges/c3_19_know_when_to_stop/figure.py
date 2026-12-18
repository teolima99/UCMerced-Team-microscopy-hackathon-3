"""Main figure: the blind first version, with the corrected one as a thin line.   python figure.py DATA OUT_FIRST OUT   -> result.png"""
import pathlib, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from reliable_sem.core import Dataset
from method import blocks

COLOR = {"AsCast": "#0072B2", "Q980_0h_WC": "#D55E00", "Q980_9h_AC": "#009E73"}


def draw(steps, masks, d, file, after=None, example="AsCast_Detail_Nital"):
    """steps, masks: the version to show; after: steps of the corrected version, drawn only as a mean line."""
    f, ax = plt.subplots(1, 3, figsize=(16, 5)); L = steps[steps.ladder]
    g = L.groupby(["specimen", "n"])[["error", "cost"]].mean().reset_index()
    for s, x in g.groupby("specimen"):
        ax[0].plot(x.cost / 2**20, x.error, "o-", color=COLOR[s], label=s)
    m = g.groupby("n")[["cost", "error"]].mean(); ax[0].plot(m.cost / 2**20, m.error, "ks-", lw=2.5, label="mean of 3 specimens")
    if after is not None:
        a = after[after.ladder].groupby(["specimen", "n"])[["error", "cost"]].mean().groupby("n").mean(); ax[0].plot(a.cost / 2**20, a.error, "k:", lw=1.5, label="mean after correction (not blind)")
    b = (L[L.n == 1].training_mean - L[L.n == 1].reference).abs().groupby(L.specimen).mean().mean()
    ax[0].axhline(b, color="gray", ls="--"); ax[0].text(20, b + .4, "training-average fraction", ha="right", color="gray")
    ax[0].set(xscale="log", xlabel="cost: dwell per pixel, summed over views (µs)", ylabel="error of the carbide fraction (points)", ylim=(0, 37), title="Blind result: more views do not lower the error")
    for x, t in zip(m.cost / 2**20, ("low BSE", "+ low SE", "+ high BSE", "+ high SE")): ax[0].annotate(t, (x, 23), rotation=90, fontsize=8, ha="center", va="bottom")
    ax[0].legend(fontsize=8, loc="upper center", ncol=2)
    o = L[L.n == 1]
    for s, x in o.groupby("specimen"): ax[1].scatter(x.bound, x.error, color=COLOR[s], s=50, label=s)
    v = np.geomspace(1, 110, 50); ax[1].plot(v, v, color="gray", lw=1); ax[1].text(25, 33, "above: bound broken", fontsize=8, color="gray", ha="right")
    ax[1].axvspan(1, 5, color="green", alpha=.1); ax[1].axhline(5, color="red", ls=":"); ax[1].text(1.1, 5.8, "tolerance", color="red", fontsize=8); ax[1].text(1.1, 55, "would be accepted", color="green", fontsize=9)
    ax[1].set(xscale="log", xlim=(1, 110), ylim=(0, 60), xlabel="error bound given with the measurement (points)", ylabel="true error (points)", title="Low BSE, 12 regions: none is accepted")
    ax[1].legend(fontsize=8, loc="center right")
    y = blocks(d.label(example)).mean((2, 3)) > .5; p = masks[example + "__bse_low"]; im = blocks(d.image(example, "bse_low")).mean((2, 3))
    ax[2].imshow(im, cmap="gray"); ax[2].contour(y, [.5], colors="#FFD400", linewidths=1.5); ax[2].contour(p, [.5], colors="#00E5FF", linewidths=1.5); ax[2].axis("off")
    ax[2].set_title(f"{example}: reference {100 * y.mean():.0f} % (yellow), ours {100 * p.mean():.0f} % (cyan)", fontsize=10)
    f.tight_layout(); f.savefig(file, dpi=110); return f


if __name__ == "__main__":
    first, out = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    draw(pd.read_csv(first / "steps_0.csv"), np.load(first / "masks_0.npz"), Dataset(sys.argv[1]), "result.png", pd.read_csv(out / "steps_0.csv"))

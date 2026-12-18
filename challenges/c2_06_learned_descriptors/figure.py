"""Main figure from results_j1j2_test.json and results_aniso_test.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
KIND = {"ceiling": "#52514e", "physics": "#2a78d6", "baseline": "#eda100", "learned": "#e34948"}
ROWS = [("ceiling: couplings known", "Ceiling: couplings known", "ceiling"),
        ("all physics", "All physics descriptors", "physics"),
        ("energies, x + y + diagonal", "Bond energies x, y, diagonal", "physics"),
        ("energies, nearest + next", "Energies, nearest + next", "physics"),
        ("12 configurations (organisers)", "12 configurations (organisers)", "physics"),
        ("all physics, atoms read from image", "All physics, atoms read from image", "physics"),
        ("inverse Ising, atoms read from image", "Inverse Ising, atoms read from image", "physics"),
        ("learned", "Learned, no symmetry given", "learned"),
        ("imposed", "Learned, symmetry imposed", "learned"),
        ("k-means windows (organisers)", "k-means windows (organisers)", "baseline"),
        ("PCA of power spectrum", "PCA of power spectrum", "baseline"),
        ("CNN, untrained", "Same network, untrained", "baseline"),
        ("PCA of pixels", "PCA of pixels", "baseline")]


def get(res, plane, key, name):
    """Values of one row; the learned descriptor is averaged over its three seeds."""
    d = res[name]
    if key == "learned":
        return [d[f"{plane}_learned_s{i}"] for i in range(3)]
    return [d[f"{plane}_imposed" if key == "imposed" else key]]


def main():
    R = {p: json.load(open(f"results_{p}_test.json")) for p in ("j1j2", "aniso")}
    inverse = json.load(open("results_inverse.json"))
    for p in R:
        R[p]["acc"]["inverse Ising, atoms read from image"] = inverse[p]["inverse Ising, atoms read from image"]
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.05]}, layout="constrained")
    y = np.arange(len(ROWS))[::-1]
    for a, p, title in [(ax[0], "j1j2", "Square-symmetric material (K1, K2)"), (ax[1], "aniso", "Material with Kx and Ky different")]:
        for yy, (key, _, kind) in zip(y, ROWS):
            v = np.mean(get(R[p], p, key, "acc"), 0)
            m, e = v.mean(), v.std(ddof=1) / len(v) ** .5
            a.errorbar(m, yy, xerr=e, fmt="o", ms=7, color=KIND[kind], lw=2)
            a.text(m, yy + .24, f"{m:.2f}", ha="center", color=MUTED, fontsize=8)
        a.axvline(.5, color=MUTED, lw=1, ls=":")
        a.set(title=title, xlim=(.47, .9), ylim=(-.6, len(ROWS) - .2), xlabel="accuracy on pairs of unseen parameters (0.5 = chance)")
        a.grid(axis="x", color=GRID, lw=.8)
    ax[0].set_yticks(y, [r[1] for r in ROWS])
    ax[1].set_yticks(y, [])
    ops = ["shift", "rotate 90", "mirror", "spin flip", "stagger (no symmetry)"]
    a = ax[2]
    for k, (p, key, label, color, mark) in enumerate([("j1j2", "learned", "square material, no symmetry given", "#e34948", "o"),
                                                      ("aniso", "learned", "Kx and Ky different, no symmetry given", "#4a3aa7", "s"),
                                                      ("aniso", "imposed", "Kx and Ky different, symmetry imposed", "#eda100", "^")]):
        v = [np.mean(get(R[p], p, key, "acc"))] + list(np.mean([[r[o] for o in ops] for r in get(R[p], p, key, "moved")], 0))
        a.plot(np.arange(len(v)) + .12 * (k - 1), v, mark, ms=8, color=color, label=label)
    a.axhline(.5, color=MUTED, lw=1, ls=":")
    a.set_xticks(range(len(ops) + 1), ["none", "shift", "rotate\n90 deg", "mirror", "spin\nflip", "stagger\n(not one)"])
    a.set(title="Which changes does the network ignore?", ylabel="accuracy, classifier fitted on untransformed images", xlim=(-.4, 5.6), ylim=(.47, .9))
    a.grid(axis="y", color=GRID, lw=.8)
    a.legend(frameon=False, fontsize=8, loc="upper left")
    for a in ax:
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(length=0)
    fig.savefig("fig.png", dpi=140)


if __name__ == "__main__":
    main()

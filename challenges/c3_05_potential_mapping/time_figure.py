"""Figures for the energy itself.

python time_figure.py maps     energy_map.png: true energy and ours, same colour scale, one exponential and one Morse surface
python time_figure.py curve    energy_time.png: error against measuring time on the 30 test surfaces
The surfaces shown are not picked by eye: in each family, the test surface whose contrast error of the total energy after the
longest time is the median of the 15.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from surfaces import HERE, Surface
from time_curve import GOOD, STRATEGIES, TIMES, acquisitions, load, pick, refit
from reconstruct import grid

LAST = TIMES[-1]
NAMES = dict(exp="model's own formula", morse="Morse + van der Waals")


def typical(rows, fam):
    e = pick(rows, "contrast_total", fam, strategy="spacefill", T=LAST)
    ids = sorted({r["surface"] for r in rows if r["family"] == fam})
    return int(ids[np.argsort(e)[len(e) // 2]])


def maps(out=HERE / "energy_map.png", pairs=None):
    rows, choice = load("test"), json.loads((HERE / "time_settings.json").read_text())
    pairs = pairs or [(f, typical(rows, f)) for f in ("exp", "morse")]
    cols = [("spacefill", 16.5, "Evenly spread, 16.5 s"), ("adaptive", 16.5, "Adaptive, 16.5 s"), ("spacefill", LAST, f"Evenly spread, {LAST:.0f} s")]
    n = len(pairs)
    fig, axs = plt.subplots(2 * n, 4, figsize=(11.5, 5.3 * n + .4), layout="constrained", squeeze=False)
    for i, (fam, sid) in enumerate(pairs):
        surf = Surface(sid, fam)
        p, _ = grid(dict(x=(0, 20), y=(0, 20)), 61, np.array([0.]))
        truth = surf.values(p)
        got = {}
        for s in ("spacefill", "adaptive"):
            for name, t, acq, b, md in acquisitions(sid, fam, (s,), (16.5, LAST) if s == "spacefill" else (16.5,)):
                basis, post, _ = refit(acq, b, md, choice[name][str(t)], t)
                got[name, t] = {q: basis.energy(p, q) @ post.mu for q in ("total", "apex")}
        for k, q in enumerate(("total", "apex")):
            ims = [truth[q]] + [got[s, t][q] for s, t, _ in cols]
            ims = [1e3 * (v - v.mean()).reshape(61, 61) for v in ims]
            lim = np.abs(ims[0]).max()
            row = axs[2 * i + k]
            for ax, im, title in zip(row, ims, ["TRUE"] + [c[2] for c in cols]):
                h = ax.imshow(im, origin="lower", extent=(0, 20, 0, 20), vmin=-lim, vmax=lim, cmap="RdBu_r")
                e = np.sqrt(np.mean((im - ims[0]) ** 2))
                ax.set_title(title + (f"\nerror {e:.0f} meV" if im is not ims[0] else f"\na flat map has error {np.sqrt(np.mean(im ** 2)):.0f} meV"), fontsize=10)
                ax.set_xticks([0, 10, 20])
                ax.set_yticks([0, 10, 20])
            row[0].set_ylabel(f"{'TOTAL energy' if q == 'total' else 'APEX part'}\n{NAMES[fam]}\ny (Å)", fontsize=10)
            fig.colorbar(h, ax=row, label="meV, mean removed", shrink=.85, extend="both")
    for ax in axs[-1]:
        ax.set_xlabel("x (Å)")
    fig.savefig(out, dpi=110)
    print("surfaces shown", pairs, "->", out)


def curve():
    rows = load("test")
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5), layout="constrained")
    style = dict(spacefill=("Evenly spread points (simple method)", "#222222", "o", "-"), adaptive=("Adaptive", "#0072B2", "s", "-"),
                 planned=("Adaptive plan, far to near", "#56B4E9", "^", "--"), focused=("Focused", "#D55E00", "v", "--"))
    for ax, q, title in zip(axs, ("contrast_total", "contrast_apex"), ("TOTAL energy (what was asked)", "APEX part")):
        for s in STRATEGIES:
            lab, col, mk, ls = style[s]
            ts = STRATEGIES[s][3]
            v = np.array([pick(rows, q, strategy=s, T=t) for t in ts])
            ax.plot(ts, v.mean(1), marker=mk, ls=ls, color=col, label=lab, ms=5)
            if s == "spacefill":
                ax.fill_between(ts, *np.percentile(v, [25, 75], axis=1), color=col, alpha=.12, lw=0, label="its middle half of the surfaces")
        f = pick(rows, q, strategy="flat").mean()
        ax.axhline(f, color="#B00020", lw=1.2, label="Flat map (no information)")
        ax.axhline(GOOD * f, color="#B00020", lw=1, ls=":", label="Half of it")
        ax.set_xscale("log")
        ax.set_xticks(TIMES, [f"{t:g}" for t in TIMES])
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_xlabel("Measuring time (s)")
        ax.set_ylabel("Error of the lateral contrast (meV)")
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axs[1].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.savefig(HERE / "energy_time.png", dpi=120)


if __name__ == "__main__":
    {"maps": maps, "curve": curve}[sys.argv[1]]()

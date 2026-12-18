"""Figure of the result on the 50 validation scans.   python figure.py RUN_DIR [NAME]   (RUN_DIR as for table.py)"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from table import load, tau_of, metrics

run, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ours"
NAMES = ("clean", "gradual blunting", "abrupt fracture", "double tip", "debris pickup")
GREY, BLUE, RED = "#8a8a8a", "#0072b2", "#d55e00"
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
rng = np.random.default_rng(0)
for k, (who, col) in enumerate((("base", GREY), (name, BLUE))):
    tr, va = load(f"{run}/{who}_train", "train"), load(f"{run}/{who}_val", "val")
    tau = tau_of(tr)                                   # baseline: the rule, as its authors use it
    if who == name:                                    # ours: no clean training scan may alarm (the value in tau.txt)
        tau = float(np.nextafter(max(r["p_deg"].max() for r in tr if r["degradation_class"] == 0), np.inf))
    s = metrics.score_scans(va, tau)
    for r in s["per_scan"]:
        if r["degradation_class"]:
            x = r["degradation_class"] + (k - .5) * .36 + rng.uniform(-.1, .1)
            ok = r["outcome"] == "valid"
            a.scatter(x, r["latency_lines"] + 1, s=34, color=col if ok else "none", edgecolor=col, marker="o" if ok else "X", lw=1.2, zorder=3)
    L = s["latency_lines"]
    a.plot([], [], "o", color=col, label=f"{'organisers baseline' if who == 'base' else 'ours'}: mean {L['mean']:.0f}, median {L['median']:.0f} lines; "
           f"{s['trigger_outcomes_degraded']['missed'] + s['trigger_outcomes_degraded']['premature']} of 40 missed or early")
    if who == name:
        ours, tau_ours = va, tau
a.set_yscale("log"); a.set_ylim(.8, 6000); a.set_yticks([1, 2, 11, 101, 1001]); a.set_yticklabels(["0", "1", "10", "100", "1000"])
a.set_xticks(range(1, 5)); a.set_xticklabels(NAMES[1:]); a.set_ylabel("scan lines lost after the damage")
a.set_title("Delay of the alarm, 40 damaged validation scans\n(crosses: no alarm or alarm too early, counted as the rest of the scan)", fontsize=10)
a.legend(loc="upper left", fontsize=8.5, frameon=False); a.grid(axis="y", alpha=.3)
for c, col in zip((0, 1, 2, 3, 4), (GREY, BLUE, RED, "#009e73", "#cc79a7")):
    r = next(r for r in ours if r["degradation_class"] == c and not r["real"])
    on = r["onset_line"] if c else 512
    y = np.arange(len(r["p_deg"])) - on
    b.plot(y, r["p_deg"], color=col, lw=1.3, label=NAMES[c])
b.axvline(0, color="k", lw=.8, ls=":"); b.axhline(tau_ours, color="k", lw=.8, ls="--")
b.text(-195, tau_ours - .06, f"alarm threshold {tau_ours:.3f}", fontsize=8)
b.set_xlim(-200, 200); b.set_xlabel("scan line, counted from the true damage (clean scan: from line 512)"); b.set_ylabel("probability that the tip is damaged")
b.set_title("One validation scan of each kind, line by line", fontsize=10); b.legend(fontsize=8.5, frameon=False, loc="center left")
plt.tight_layout(); plt.savefig("c310_result.png", dpi=110)
print("c310_result.png")

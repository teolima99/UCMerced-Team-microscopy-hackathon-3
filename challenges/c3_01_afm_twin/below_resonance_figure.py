"""Figure of the two blind tests of below_resonance.py (task 2): largest push per sample, frozen method against the program's search, from results/below_resonance_tests.json."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open("results/below_resonance_tests.json")); fig, ax = plt.subplots(figsize=(5, 4.6))
for name, mk in (("A", "o"), ("B", "s")):
    for r in d["tests"][name]["samples"]:
        x, y, bad = r["search"]["push"], r["frozen"]["push"], not r["frozen_pass_1_2"]
        ax.scatter(x, y, marker=mk, s=40, facecolor="none" if bad else "#1f5fa8", edgecolor="#c0392b" if bad else "#1f5fa8", lw=1.5)
        ax.annotate(r["sample"] + (" TipCheck" if r["surface"] == "TipCheck" else ""), (x, y), xytext={"B3": (4, -10), "B5": (5, -13)}.get(r["sample"], (4, 3)), textcoords="offset points", fontsize=7)
ax.plot([8, 200], [8, 200], color="grey", lw=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(8, 200); ax.set_ylim(8, 200)
ax.set_xlabel("present search (auto.py), largest push, nN"); ax.set_ylabel("driven below resonance, largest push, nN")
ax.set_title("12 new samples: circles first test, squares second\nopen red = fails the net-push criterion (TipCheck); line = same push", fontsize=9)
fig.tight_layout(); fig.savefig("below_resonance.png", dpi=130)

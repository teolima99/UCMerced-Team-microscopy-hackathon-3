"""Every number of the README about the factory, counted again from the saved results of this folder.   python tables.py"""
import csv
import json
import statistics as st
from collections import defaultdict
from math import comb
from pathlib import Path

H = Path(__file__).resolve().parent
TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]


def interval(k, n):
    """exact (Clopper-Pearson) 95 % interval of a rate, in percent"""
    at_most = lambda k, p: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))

    def root(f):
        a, b = 0.0, 1.0
        for _ in range(60):
            a, b = ((a + b) / 2, b) if f((a + b) / 2) > 0.025 else (a, (a + b) / 2)
        return a
    return 100 * (1 - root(lambda q: 1 - at_most(k - 1, 1 - q)) if k else 0), 100 * (root(lambda p: at_most(k, p)) if k < n else 1)


calls = list(csv.DictReader(open(H / "log/calls.csv")))
tokens, number = defaultdict(int), defaultdict(int)
for c in calls:
    tokens[c["task"], c["start"]] += int(c["tokens_input"] or 0) + int(c["tokens_output"] or 0)
    number[c["task"], c["start"]] += c["seconds"] != ""
starts = list(csv.DictReader(open(H / "log/starts.csv")))
for s in starts:                                                             # the summary agrees with the single calls
    assert tokens[s["task"], s["start"]] == int(s["tokens_input"]) + int(s["tokens_output"]) and number[s["task"], s["start"]] == int(s["calls"])
print("all starts: %d, %d answered calls, %.2f dollars, simulator %.1f hours" % (len(starts), sum(number.values()), sum(float(s["usd"]) for s in starts), sum(float(s["simulator_seconds"]) for s in starts) / 3600))
for group in ("first starts", "repeats"):
    print("\n%s\ntask | passed | 95 %% interval | median dollars (range) | median calls | median tests | median simulator minutes" % group)
    for t in TASKS:
        r = [s for s in starts if s["task"] == t and s["counted_in"] == group]
        k, v = sum(s["outcome"] == "passed" for s in r), lambda f: [float(s[f]) for s in r]
        print("%-19s %d/%d  %.0f-%.0f %%  %.2f (%.2f-%.2f)  %g  %g  %.0f" % (t, k, len(r), *interval(k, len(r)), st.median(v("usd")), min(v("usd")), max(v("usd")),
              st.median(v("calls")), st.median(v("tests")), st.median(v("simulator_seconds")) / 60))
print("\nnot counted:", *("%s start %s (%s, %s, %s dollars)" % (s["task"], s["start"], s["counted_in"], s["outcome"], s["usd"]) for s in starts if "," in s["counted_in"]), sep="\n  ")
first_gate = [next(x for x in csv.DictReader(open(H / "log/tests.csv")) if (x["task"], x["start"]) == (s["task"], s["start"]) and x["gate"]) for s in starts
              if s["counted_in"] == "repeats" and s["outcome"] == "passed"]
print("repeats that passed: %d, of them at the first gate attempt: %d" % (len(first_gate), sum(x["gate"] == "10/10" for x in first_gate)))

cases = [json.loads(v) for v in open(H / "results/final_cases.jsonl")]
score = lambda r: st.mean(x["ok"] for x in r) / (1 + st.mean(x["seconds"] for x in r) / 300) if r else 0.0
print("\nfinal cases, seeds 13001-13030: passed, mean seconds; the kit's score")
for side in ("factory_first_start", "earlier_sessions", "simple_references"):
    r = [[c for c in cases if c["side"] == side and c["task"] == t] for t in TASKS]
    print("%-20s" % side, "  ".join("%d/%d %.0f s" % (sum(x["ok"] for x in v), len(v), st.mean(x["seconds"] for x in v)) if v else "no skill" for v in r),
          "| score %.3f, four tasks without particles %d/120" % (st.mean(score(v) for v in r), sum(x["ok"] for i, v in enumerate(r) for x in v if i != 3)))
    e = [x["relative_error"] for x in r[4]]
    print(" " * 20, "count error mean %.1f %%, worst %.1f %%" % (100 * st.mean(e), 100 * max(e)), "| particles: lowest F1 %.2f" % min(x["f1"] for x in r[3]) if r[3] else "")
true = [c["true"] for c in cases if c["side"] == "simple_references" and c["task"] == "raster_count"]
e = [abs(227 - n) / n for n in true]
print("always answering 227: %d/%d, mean error %.1f %%" % (sum(v <= 0.15 for v in e), len(e), 100 * st.mean(e)))
later = [c for c in cases if c["side"].startswith("factory_start_")]
print("\nlater starts, seeds 13001-13010: %d/%d" % (sum(c["ok"] for c in later), len(later)))
for side in sorted({(c["task"], c["side"]) for c in later}):
    r = [c for c in later if (c["task"], c["side"]) == side]
    print("  %-19s %-17s %d/%d %s" % (*side, sum(c["ok"] for c in r), len(r), "lowest F1 %.2f" % min(c["f1"] for c in r) if "f1" in r[0] else ""), [c["seed"] for c in r if not c["ok"]] or "")
other = defaultdict(list)
for v in open(H / "results/other_checks.jsonl"):
    x = json.loads(v)
    other[x["check"], x["task"], x["start_number"]].append(x)
print("\nother checks")
for k, r in other.items():
    print("  %s | %s start %d: %d/%d" % (*k, sum(x["ok"] for x in r), len(r)), ["%.2f" % x["f1"] for x in r] if "f1" in r[0] else "")

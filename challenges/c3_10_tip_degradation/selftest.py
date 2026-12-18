"""Three checks of detector.py on practice scans, with the organisers' own harness.   python selftest.py [N_SCANS]

1. repeatable: two runs of the same scan give the same numbers to the last bit;
2. causal: with every line after a cut replaced by a decoy, the answers up to the cut do not change (harness.audit_causality);
3. fast enough: time per line on one CPU thread.
Needs the kit (KIT310, default ../../data/3.10/kit) for its harness and the practice scans."""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.environ.get("KIT310", os.path.join(HERE, "../../data/3.10/kit"))
sys.path[:0] = [HERE, os.path.join(KIT, "code")]
from evaluation import harness, row_container  # noqa: E402
from detector import TipDetector  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
entries = json.load(open(f"{KIT}/data/gated/val/manifest.json"))
for e in entries[:: max(1, len(entries) // n)][:n]:
    with row_container.open_rows(f"{KIT}/data/gated/val/{e['file']}", e) as rows:
        tr, rt = np.empty(rows.shape, np.float32), np.empty(rows.shape, np.float32)
        for _ in range(rows.shape[0]):
            y, tr[y], rt[y] = rows.next_line()
            rows.submit(y, (0.0, [1, 0, 0, 0, 0]))
        info = dict(rows.info)
    t = time.perf_counter(); a = harness.run_scan(TipDetector, tr, rt, info); t = time.perf_counter() - t
    b = harness.run_scan(TipDetector, tr, rt, info)
    same = np.array_equal(a["p_deg"], b["p_deg"]) and np.array_equal(a["class_probs"], b["class_probs"])
    harness.audit_causality(TipDetector, tr, rt, info, a, [300, 700], seed=1)      # raises CausalityError if a future line is used
    print(f"{e['scan_id']}: repeatable {same} | causal at cuts 300 and 700: True | {t:.1f} s per scan, {1000 * t / len(tr):.1f} ms per line", flush=True)
    assert same
print("all checks passed")

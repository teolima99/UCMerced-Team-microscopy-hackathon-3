"""Copies the RUN lines of a job log (standard input) into runs.jsonl, once each, and prints a table."""
import json, sys
from pathlib import Path

path = Path(__file__).resolve().parent / "runs.jsonl"
rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
have = {(r["name"], r["seed"]) for r in rows}
for line in sys.stdin:
    if line.startswith("RUN "):
        r = json.loads(line[4:])
        if (r["name"], r["seed"]) not in have:
            rows.append(r); have.add((r["name"], r["seed"]))
path.write_text("".join(json.dumps(r) + "\n" for r in rows))
keys = ["mIoU", "IoU_martensite", "precision_martensite", "recall_martensite", "fraction_error", "fraction_abs_error", "small_islands_found", "boundary_F1"]
print(f"{'':22s}" + " ".join(f"{k[:12]:>12s}" for k in keys) + "   seconds")
for r in rows:
    print(f"{r['name'] + ':' + str(r['seed']):22s}" + " ".join(f"{r['val'][k]:12.3f}" for k in keys) + f"   {r['train_seconds']:.0f}", r["loss_curve"][-1], r.get("val_no_tta_mIoU", ""))

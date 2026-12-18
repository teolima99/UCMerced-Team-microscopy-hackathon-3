"""Scores of saved predictions (folders written by the organisers' score.py run), with their metrics.   python table.py RUN_DIR NAME [NAME ...]

RUN_DIR holds NAME_train and NAME_val. Thresholds come from the 30 clean training scans only and are applied unchanged to
validation: "strict" lets none of them alarm, "rule" lets one (5 %, as the rules say). "pooled" is the organisers' own
calibration on the 40 clean scans of both splits, where validation helps to set its own threshold. Radius truth: tip parameters of the label file (check.true_radius)."""
import json, sys
import numpy as np
from gen import KIT
from check import true_radius
from evaluation import metrics


def load(folder, split):
    rec = []
    for l in json.load(open(f"{KIT}/data/release/{split}/manifest_{split}.json")):
        with np.load(f"{folder}/{l['scan_id']}.npz") as a:
            r = dict(scan_id=l["scan_id"], degradation_class=l["degradation_class"], onset_line=l["onset_line"], n_lines=a["p_deg"].size,
                     p_deg=a["p_deg"], final_class_probs=a["class_probs"][-1], seconds=json.loads(str(a["run_record"]))["seconds"],
                     real=l["sample_source"] != "analytic", label=l)
            if l["degradation_class"] in (1, 2):
                r["radius_rmse"] = metrics.radius_rmse(a["tip_radius_per_line"], true_radius(l), l["onset_line"])
        rec.append(r)
    return rec


def tau_of(rec):
    return metrics.calibrate_threshold([r["p_deg"].max() for r in rec if r["degradation_class"] == 0])


def row(rec, tau):
    s = metrics.score_scans(rec, tau); L, o = s["latency_lines"], s["trigger_outcomes_degraded"]
    c = " ".join(f"{k}:{v['mean']:.0f}" for k, v in s["latency_lines_by_class"].items() if v["n"])
    return (f"latency mean {L['mean']:6.1f} median {L['median']:6.1f} | by class {c} | valid/premature/missed {o['valid']}/{o['premature']}/{o['missed']} | "
            f"false alarms {s['false_alarm_rate_clean']:.2f} | macro-F1 {s['macro_f1']:.3f} | radius RMSE {s['radius_rmse_nm_classes_1_2']['mean']:.2f} nm")


if __name__ == "__main__":
    out = {}
    for name in sys.argv[2:]:
        tr, va = load(f"{sys.argv[1]}/{name}_train", "train"), load(f"{sys.argv[1]}/{name}_val", "val")
        peaks = sorted(r["p_deg"].max() for r in tr if r["degradation_class"] == 0)
        strict, rule, t40 = float(np.nextafter(peaks[-1], np.inf)), tau_of(tr), tau_of(tr + va)
        print(f"\n{name}: {np.mean([r['seconds'] for r in va]):.1f} s per scan. Thresholds: strict (no clean training scan alarms) {strict!r}; "
              f"rule (1 of 30 may) {rule!r}; organisers' pooled 40 clean scans {t40!r}")
        for nm, t in (("strict", strict), ("rule", rule), ("pooled", t40)):
            print(f"  {nm:6s} train     ", row(tr, t)); print(f"  {nm:6s} VALIDATION", row(va, t))
        for nm, f in (("analytic surfaces", False), ("real-like surfaces", True)):
            for sp, rec in (("train", tr), ("val", va)):
                q = [r for r in rec if r["real"] == f]
                print(f"    strict, {nm}, {sp} ({len(q)} scans):", row(q, strict))
        print("  validation confusion (strict), rows true class 0-4:", metrics.score_scans(va, strict)["confusion_true_by_predicted"])
        out[name] = dict(tau_strict=strict, tau_rule=rule, tau_40=t40, validation_strict=metrics.score_scans(va, strict), validation_rule=metrics.score_scans(va, rule))
    json.dump(out, open(f"{sys.argv[1]}/table.json", "w"), indent=1)

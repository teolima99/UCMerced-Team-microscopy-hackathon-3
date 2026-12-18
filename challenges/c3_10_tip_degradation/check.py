"""Scores of a network with the organisers' own metrics. python check.py NET.pt [NET2.pt ...]

Threshold as in the rules: the smallest one that lets at most 5 % of the clean scans raise an alarm. During development it comes
from the 30 clean training scans; the final table uses the 40 clean scans of training and validation, as the organisers do."""
import json, os, sys
import numpy as np
import torch
from gen import KIT
from evaluation import metrics, row_container


def load_split(split):
    """Public practice scans (the key is in the kit) with their labels."""
    pub = json.load(open(f"{KIT}/data/gated/{split}/manifest.json"))
    lab = {e["scan_id"]: e for e in json.load(open(f"{KIT}/data/release/{split}/manifest_{split}.json"))}
    out = []
    for e in pub:
        with row_container.open_rows(f"{KIT}/data/gated/{split}/{e['file']}", e) as rows:
            a = np.empty((2, *rows.shape), np.float32)
            for _ in range(rows.shape[0]):
                y, a[0, y], a[1, y] = rows.next_line()
                rows.submit(y, (0.0, [1, 0, 0, 0, 0]))
        l = lab[e["scan_id"]]
        out.append(dict(x=a, pitch=e["pixel_size_nm"], cls=l["degradation_class"], onset=l["onset_line"], id=e["scan_id"],
                        cat=f"{l['sample_source']}/{l['sample_category']}", reff=true_radius(l)))
    return out


def true_radius(l):
    """max(cap radius, flat radius) for every line, from the published tip parameters."""
    r, y, p, t0 = np.full(1024, 2.0), np.arange(1024), l["tip_params"], l["onset_line"]
    if l["degradation_class"] == 1:
        r[t0:] = np.minimum(2 + p["rate_nm_per_line"] * (y[t0:] - t0), p["max_radius_nm"])
    if l["degradation_class"] == 2:
        r[t0:] = max(p["radius_nm"], p["plateau_radius_nm"])
    return r


def predict(nets, scans, dev="cuda"):
    rec = []
    for s in scans:
        x, p = torch.as_tensor(s["x"], device=dev)[None], torch.tensor([float(s["pitch"])], device=dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            o = [n(x, p)[0].float() for n in nets]
        prob = torch.stack([torch.sigmoid(a[:, 0]) for a in o]).mean(0).cpu().double().numpy()
        c = torch.stack([a[:, 1:5].softmax(-1) for a in o]).mean(0).cpu().double().numpy()
        r = torch.stack([a[:, 5] * 10 for a in o]).mean(0).cpu().numpy()
        rec.append(dict(scan_id=s["id"], degradation_class=s["cls"], onset_line=s["onset"], n_lines=len(prob), p_deg=prob,
                        final_class_probs=np.concatenate([[1 - prob[-1]], prob[-1] * c[-1]]), radius=np.maximum(r, 2.0), cat=s["cat"], pitch=s["pitch"]))
        if s["cls"] in (1, 2):
            rec[-1]["radius_rmse"] = metrics.radius_rmse(rec[-1]["radius"], s["reff"], s["onset"])
    return rec


def tau_of(rec):
    return metrics.calibrate_threshold([r["p_deg"].max() for r in rec if r["degradation_class"] == 0])


def line(rec, tau):
    s = metrics.score_scans(rec, tau); L = s["latency_lines"]
    c = {k: round(v["mean"]) for k, v in s["latency_lines_by_class"].items() if v["n"]}
    return (f"tau {tau:.3f} latency mean {L['mean']:.0f} median {L['median']:.0f} by class {c} {s['trigger_outcomes_degraded']} FAR {s['false_alarm_rate_clean']:.2f} "
            f"macro-F1 {s['macro_f1']:.3f} radius RMSE {s['radius_rmse_nm_classes_1_2']['mean']:.2f} nm")


def summary(net, scans):
    rec = predict([net], scans)
    return line(rec, tau_of(rec))


if __name__ == "__main__":
    from net import Net
    nets = []
    for f in sys.argv[1:]:
        n = Net().cuda().eval(); n.load_state_dict(torch.load(f, weights_only=True)); nets.append(n)
    tr, va = predict(nets, load_split("train")), predict(nets, load_split("val"))
    tau = tau_of(tr + va)
    print("train, never trained on:", line(tr, tau)); print("validation:", line(va, tau))
    print("confusion (rows: true class)", metrics.score_scans(va, tau)["confusion_true_by_predicted"])
    for r in va:
        t = metrics.predicted_onset(r["p_deg"], tau)
        print(r["scan_id"], r["cat"], int(r["pitch"]), "class", r["degradation_class"], "->", metrics.predicted_class(t, r["final_class_probs"]), "onset", r["onset_line"], "->", t)

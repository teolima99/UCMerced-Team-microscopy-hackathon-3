"""The flag for spoiled wells on the real photos as they are, with the network that never saw the colour. -> results/false_alarms.json, plates.png

    python false_alarms.py              needs results/flags_left_out.npz (train_flags.py); 2 minutes
"""
import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE, INDEX, PHOTOS, WELLS, our_filter, photo, scoring

Z, F = np.load(os.path.join(HERE, "results", "flags_left_out.npz")), our_filter()
NETS = {c: dict({k: F.PAR[k] for k in ("b", "pattern")}, **{k.split("/")[1]: Z[k] for k in Z.files if k.startswith(c)}) for c in ("green", "orange", "blue")}   # b, pattern: colour only


def flags(p, par):
    F.PAR = par
    return {w for w, s in zip(WELLS, F.spoiled(F.features(photo(p), [p["wells"][w] for w in WELLS], p["radius"]))) if s}


def patch(p, w, half=1.35):
    (x, y), r, im = p["wells"][w], int(half * p["radius"]), photo(p)
    return im[max(0, y - r):y + r, max(0, x - r):x + r]


if __name__ == "__main__":
    upload, rows, seen, false_up = dict(np.load(os.path.join(HERE, "submission", "params.npz"))), [], defaultdict(list), [0, 0]
    for n, p in enumerate(PHOTOS):
        bad = flags(p, NETS[p["set"].split("_")[1]])
        up = flags(p, upload)
        false_up[0] += len(up - set(p["anomalies"])); false_up[1] += len(up & set(p["anomalies"]))
        for w in WELLS:
            liquid = p["liquids"].get(w)
            if liquid and w not in p["anomalies"]:
                seen[p["set"], liquid].append(w in bad)
            if w in bad:
                rows.append(dict(photo=n, file=p["file"], set=p["set"], time=p["time"], well=w, liquid=liquid, right=w in p["anomalies"]))
    wrong = [r for r in rows if not r["right"]]
    made = {k: v for k, v in seen.items() if k[0].startswith("production")}
    # a live run looks at the well just filled: the trial photos, named trial-13-C5
    trials = defaultdict(list)
    for n, p in enumerate(PHOTOS):
        name = p["id"].split("/")[-1].split("-")
        if name[0] == "trial" and name[-1] not in p["anomalies"] and name[-1] in p["liquids"]:
            trials[p["id"]].append(any(r["photo"] == n and r["well"] == name[-1] for r in rows))
    out = dict(photos=len(PHOTOS), wells=24 * len(PHOTOS), flags=len(rows), right=len(rows) - len(wrong), wrong=len(wrong), really_spoiled=sum(len(p["anomalies"]) for p in PHOTOS),
               wrong_by_set=Counter(r["set"] for r in wrong), wrong_on_empty_wells=sum(r["liquid"] is None for r in wrong),
               liquids_in_the_runs=len(made), flagged_at_least_once=sum(any(v) for v in made.values()), flagged_in_half_of_their_photos=int(sum(np.mean(v) >= 0.5 for v in made.values())),
               trials=len(trials), trials_new_well_flagged_in_every_photo=[k for k, v in trials.items() if all(v)], trials_new_well_flagged_at_least_once=[k for k, v in trials.items() if any(v)],
               upload_file_wrong=false_up[0], upload_file_right=false_up[1], rows=rows)
    json.dump(out, open(os.path.join(HERE, "results", "false_alarms.json"), "w"), indent=1, default=float)
    print({k: v for k, v in out.items() if k != "rows"})

    # picture: a trial photo with the most false alarms as it is and after the filter, the photo with the hand, and the first false alarm of the eight liquids with the most
    often = Counter(r["photo"] for r in wrong if "trial" in r["file"] and r["liquid"] and not PHOTOS[r["photo"]]["anomalies"])
    shown, hand = max(often, key=lambda n: (often[n], -n)), next(n for n, p in enumerate(PHOTOS) if p["anomalies"])
    fig = plt.figure(figsize=(15, 5.6), constrained_layout=True)
    top, low = fig.subfigures(2, 1, height_ratios=[1.45, 1])
    ax = top.subplots(1, 3)
    for a, n, done in zip(ax, (shown, shown, hand), (False, True, False)):
        p = PHOTOS[n]
        F.PAR = NETS[p["set"].split("_")[1]]
        a.imshow(F.correct(photo(p), scoring.info_for(p, INDEX["plastic_rgb"]))[0] if done else photo(p))
        for r in rows:
            if r["photo"] == n and (done or n == hand):
                a.add_patch(plt.Circle(p["wells"][r["well"]], 1.15 * p["radius"], fill=False, lw=2.5, color="#00e000" if r["right"] else "red"))
        a.set_xlim(min(x for x, _ in p["wells"].values()) - 90, max(x for x, _ in p["wells"].values()) + 90); a.set_ylim(max(y for _, y in p["wells"].values()) + 80, min(y for _, y in p["wells"].values()) - 80); a.axis("off")
    ax[0].set_title("A trial photo, as the phone gives it"); ax[1].set_title("After our filter. Red: called spoiled, wrongly"); ax[2].set_title("The one photo with a hand. Green: rightly called spoiled")
    ax = low.subplots(1, 8)
    low.suptitle("Wells wrongly called spoiled, close up (one each for the eight liquids with the most false alarms)")
    for a, (liquid, _) in zip(ax, Counter(r["liquid"] for r in wrong if r["liquid"]).most_common(8)):
        r = next(r for r in wrong if r["liquid"] == liquid)
        a.imshow(patch(PHOTOS[r["photo"]], r["well"])); a.axis("off"); a.set_title(liquid.replace(":", ", "), fontsize=9)
    fig.savefig(os.path.join(HERE, "plates.png"), dpi=90)

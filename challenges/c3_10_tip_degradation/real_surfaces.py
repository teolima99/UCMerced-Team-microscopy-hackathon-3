"""Real AFM height images as base surfaces for the training simulator.   python real_surfaces.py OUT_DIR

Source: Heath-AFM-Lab/afMLevel-data on Hugging Face (CC BY 4.0), reference-levelled images of its training split.
Every image of the Pyne Lab (the two DNA studies the organisers draw their real scans from) is left out, so no image
that can be behind a practice or a hidden test scan is ever seen in training. Each kept image is centre-cropped to a
square and resampled to 1024 x 1024; heights stay in nm. Output: real_surfaces.npy (float16) and real_surfaces.txt."""
import csv, os, sys
import numpy as np

MIN_SIDE = 400


def build(out):
    import tifffile, torch
    from huggingface_hub import snapshot_download
    d = snapshot_download("Heath-AFM-Lab/afMLevel-data", repo_type="dataset", local_dir=out + "/raw",
                          allow_patterns=["train/Levelled/*", "train/training_data_sources.csv"])
    keep, names, log = [], [], {}
    for r in csv.DictReader(open(d + "/train/training_data_sources.csv", encoding="latin-1")):
        src = r["Source"].split(" - ")[0].strip()
        f = f"{d}/train/Levelled/" + r["new_name"].replace("image", "levelled")
        why = "kept"
        if "Pyne" in r["Source"]:
            why = "organisers' source"
        elif not os.path.exists(f):
            why = "no file"
        else:
            z = np.asarray(tifffile.imread(f), np.float32)
            if z.ndim != 2 or min(z.shape) < MIN_SIDE:
                why = "small"
            elif not np.isfinite(z).all() or not 0.5 < np.ptp(z) < 300:
                why = "height range"
            else:
                n = min(z.shape); i, j = (z.shape[0] - n) // 2, (z.shape[1] - n) // 2
                z = torch.from_numpy(z[i:i + n, j:j + n].copy())[None, None]
                z = torch.nn.functional.interpolate(z, (1024, 1024), mode="bicubic", align_corners=False)[0, 0].numpy()
                keep.append((z - np.median(z)).astype(np.float16)); names.append(f"{r['new_name']} {n} {np.ptp(z):.1f} {src}")
        log[(src, why)] = log.get((src, why), 0) + 1
    np.save(out + "/real_surfaces.npy", np.stack(keep))
    open(out + "/real_surfaces.txt", "w").write("\n".join(names) + "\n")
    for k in sorted(log):
        print(log[k], *k)
    p = np.array([float(n.split()[2]) for n in names]); s = np.array([int(n.split()[1]) for n in names])
    print(len(keep), "kept; relief nm percentiles 5/25/50/75/95:", np.percentile(p, [5, 25, 50, 75, 95]).round(1),
          "| side px:", dict(zip(*np.unique(s, return_counts=True))))


if __name__ == "__main__":
    build(sys.argv[1])

"""The organisers' SrTiO3 U-Net example (STO_unet.py, downloaded, not changed) put to work on In2Se3.
python example.py data NAME CELLS...   writes a training set in the folder form their script reads: `organisers` = the 700 development + 150 validation images; `drawn` = the images of varied.py; any other name = new images from multislice cells
python example.py train NAME SEED [START]   their training with their default settings; START = a set whose network of the same seed is the starting point"""
import csv, json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; X = ROOT / "outputs/1.20/example"; CODE = X / "code/STO_unet.py"
URL = "https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.20_Accurate%20Interatomic%20Distance%20Measurement%20in%20STEM%20Images%20of%20Quintuple-Layer%20Materials/STO_unet.py"


def module():
    import importlib.util, urllib.request
    if not CODE.exists(): CODE.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(URL, CODE)
    s = importlib.util.spec_from_file_location("sto_unet", CODE); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def write(name, images, points, part):
    """part: 0 = learn, 1 = their validation set (early stopping). Their script counts the columns in two classes, Sr and TiO: here In (or Sr) and the rest."""
    from PIL import Image
    d = X / "STO_001/datasets/unet" / name; d.mkdir(parents=True, exist_ok=True); P = [Image.fromarray(np.asarray(i, np.float32)) for i in images]; P[0].save(d / "images.tif", save_all=True, append_images=P[1:])
    with open(d / "labels.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["image_id", "type", "x_px", "y_px"]); [w.writerow([i, "Sr" if k == 0 else "TiO", "%.4f" % x, "%.4f" % y]) for i, p in enumerate(points) for x, y, k in p]
    with open(d / "meta.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["image_id", "src_seed", "n_Sr", "n_TiO"]); [w.writerow([i, part[i], int((p[:, 2] == 0).sum()), int((p[:, 2] != 0).sum())]) for i, p in enumerate(points)]
    (d / "recipe.json").write_text(json.dumps(dict(name=name, images=len(images)))); print(name, len(images), "images", flush=True)


def data(name, cells, n=6000, nv=600):
    if name == "organisers":
        from data import split, image, labels
        a, b, _ = split(); S = a + b; return write(name, [image(i) for i in S], [labels(i)[:, :3] for i in S], [int(i in set(b)) for i in S])
    import torch; from bank import Bank, percent
    if name == "drawn":      # the images our network with varied crystals learned from (varied.py)
        from varied import Draw
        D = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(100); W = Draw(D); I, P, T = [], [], []
        for b in range((n + nv) // 20): v, p, k, on = W(20); on = on & (p > -.5).all(2) & (p < 255.5).all(2); I += list(percent(v)[:, 0].cpu().numpy()); P += [torch.cat([p[j], k[j][:, None]], 1)[on[j]].cpu().numpy() for j in range(20)]; T += [int(b * 20 >= n)] * 20
        return write(name, I, P, T)
    C = {0: [c for c in cells if "val_" not in c], 1: [c for c in cells if "val_" in c]}
    if not C[1]: k = max(1, len(cells) // 6); C = {0: cells[:-k], 1: cells[-k:]}
    I, P, T = [], [], []
    for part, m in ((0, n), (1, nv)):
        B = Bank([dict(np.load(c)) for c in C[part]], "cuda" if torch.cuda.is_available() else "cpu", seed=part)
        for _ in range(m // 20): v, p, k, on, _r = B(20); v = percent(v)[:, 0].cpu().numpy(); I += list(v); P += [torch.cat([p[j], k[j][:, None]], 1)[on[j]].cpu().numpy() for j in range(20)]; T += [part] * 20
    write(name, I, P, T)


def train(name, seed, start=None, extra=()):
    import torch
    m = module(); sys.argv = ["STO_unet.py", "--train", "--dataset", name, "--seed", str(seed), "--val-frac", ".5", "--no-eval", *extra] + (["--tag", "from." + start] if start else [])
    if start: w = torch.load(X / f"STO_001/models/unet/{start}/seed{seed}/model.pt", map_location="cpu", weights_only=True)["state_dict"]; new = m.build_unet; m.build_unet = lambda *a: (lambda n: (n.load_state_dict(w), n)[1])(new(*a))
    m.train_one(m.parse(), name, seed)


if __name__ == "__main__":
    if sys.argv[1] == "data": data(sys.argv[2], sys.argv[3:])
    else: a = [q for q in sys.argv[2:] if not q.startswith("+")]; train(a[0], int(a[1]), a[2] if len(a) > 2 else None, sum([q[1:].split("=") for q in sys.argv[2:] if q.startswith("+")], []))

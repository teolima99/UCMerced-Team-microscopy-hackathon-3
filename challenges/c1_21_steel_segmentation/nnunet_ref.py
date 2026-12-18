"""Reference: standard nnU-Net v2 on our split (100 epochs of 250 batches; the default is 1000).
python nnunet_ref.py prepare | score | test     (the training command is in job_nnunet.sh; 'test' only after the final choice)"""
import base64, json, os, subprocess, sys, zlib
from pathlib import Path
import numpy as np
from PIL import Image
from data import HERE, load, split
from metrics import image_row, summary

ROOT = Path(os.environ["nnUNet_raw"]) / "Dataset121_DP800"
PRE = Path(os.environ["nnUNet_preprocessed"]) / "Dataset121_DP800"
MODEL = Path(os.environ["nnUNet_results"]) / "Dataset121_DP800" / "nnUNetTrainer_100epochs__nnUNetPlans__2d"
key = lambda n: n.replace("/", "_")

if sys.argv[1] == "prepare":
    for d in ("imagesTr", "labelsTr"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    ids = split("train") + split("val")
    for n in ids:
        x, y = load(n)
        Image.fromarray(x).save(ROOT / "imagesTr" / f"{key(n)}_0000.png")
        Image.fromarray(np.where(y == 255, 2, y).astype(np.uint8)).save(ROOT / "labelsTr" / f"{key(n)}.png")
    (ROOT / "dataset.json").write_text(json.dumps(dict(channel_names={"0": "SEM"}, labels=dict(background=0, martensite=1, ignore=2), numTraining=len(ids), file_ending=".png")))
    subprocess.run(["nnUNetv2_plan_and_preprocess", "-d", "121", "-c", "2d", "-np", "4", "--verify_dataset_integrity"], check=True)
    (PRE / "splits_final.json").write_text(json.dumps([dict(train=[key(n) for n in split("train")], val=[key(n) for n in split("val")])]))
elif sys.argv[1] == "score":
    pred = {n: np.array(Image.open(MODEL / "fold_0" / "validation" / f"{key(n)}.png")) for n in split("val")}
    s = summary([image_row(pred[n], load(n)[1]) for n in split("val")])
    print("NNUNET val " + json.dumps({k: round(float(v), 4) for k, v in s.items()}), flush=True)
elif sys.argv[1] == "test":
    a, b = Path("/tmp/nn_in"), Path("/tmp/nn_out")
    a.mkdir(exist_ok=True)
    for n in split("test"):
        Image.fromarray(load(n)[0]).save(a / f"{key(n)}_0000.png")
    subprocess.run(["nnUNetv2_predict", "-i", a, "-o", b, "-d", "121", "-c", "2d", "-f", "0", "-tr", "nnUNetTrainer_100epochs"], check=True)
    for n in split("test"):
        m = np.array(Image.open(b / f"{key(n)}.png")) == 1
        print("MASK nnU-Net_ours 0", n, base64.b64encode(zlib.compress(np.packbits(m).tobytes(), 9)).decode(), flush=True)

"""Control detector for parse_gui: Faster R-CNN (torchvision, ResNet-50 FPN) fine-tuned on practice screens.

Training data: screenshots of random layouts with the kit's DOM truth (collect.py). The DOM is used for training
and scoring only; at run time the detector sees the screenshot alone.
    python detector.py train SCREENS_DIR[,SCREENS_DIR2] OUT.pt MINUTES [START.pt]
Used for the weights in this folder:
    python detector.py train SCREENS FIRST.pt 25
    python detector.py train SCREENS,SCREENS_L2 weights/detector_fp16.pt 14 FIRST.pt
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import RPNHead

TYPES = ("button", "text_field", "slider", "checkbox", "radio", "dropdown", "tab", "menu_item", "link", "image",
         "title_bar")


def build(pretrained=True):
    m = fasterrcnn_resnet50_fpn(weights="DEFAULT" if pretrained else None, weights_backbone=None,
                                min_size=1000, max_size=1600, box_detections_per_img=300,
                                rpn_pre_nms_top_n_test=2000, rpn_post_nms_top_n_test=600)
    # controls are small and wide: smaller anchors and more aspect ratios than the COCO default
    sizes = ((12,), (24,), (48,), (128,), (400,))
    ratios = ((0.15, 0.3, 0.6, 1.0, 2.0),) * 5
    m.rpn.anchor_generator = AnchorGenerator(sizes, ratios)
    m.rpn.head = RPNHead(256, 5)
    m.roi_heads.box_predictor = FastRCNNPredictor(1024, len(TYPES) + 1)
    return m


def split(folder, val_frac=0.15):
    """Whole layout seeds are held out: a seed's normal and maximised screens stay together."""
    files = sorted(Path(folder).glob("*.json"))
    seeds = sorted({json.loads(f.read_text())["seed"] for f in files})
    random.Random(0).shuffle(seeds)
    val = set(seeds[:max(1, int(len(seeds) * val_frac))])
    tr = [f for f in files if json.loads(f.read_text())["seed"] not in val]
    va = [f for f in files if json.loads(f.read_text())["seed"] in val]
    return tr, va


class Screens(torch.utils.data.Dataset):
    def __init__(self, files, crop=(1280, 832)):
        self.files, self.crop = files, crop

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = np.asarray(Image.open(f.with_suffix(".png")).convert("RGB"))
        els = json.loads(f.read_text())["elements"]
        H, W = img.shape[:2]
        cw, ch = self.crop
        x0, y0 = random.randint(0, W - cw), random.randint(0, H - ch)
        boxes, labels = [], []
        for e in els:
            b = e["bbox"]
            c = [max(b[0] - x0, 0), max(b[1] - y0, 0), min(b[2] - x0, cw), min(b[3] - y0, ch)]
            if c[2] - c[0] >= 3 and c[3] - c[1] >= 3:
                boxes.append(c); labels.append(TYPES.index(e["type"]) + 1)
        t = torch.from_numpy(img[y0:y0 + ch, x0:x0 + cw].copy()).permute(2, 0, 1).float() / 255
        return t, dict(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), labels=torch.tensor(labels, dtype=torch.int64))


def train(folders, out, minutes, start=None):
    torch.set_num_threads(2)
    parts = [split(f) for f in folders.split(",")]           # each folder is split on its own: held-out seeds stay held out
    tr, va = sum((p[0] for p in parts), []), sum((p[1] for p in parts), [])
    print("train screens", len(tr), "held-out screens", len(va), flush=True)
    dev = "cuda"
    m = build(pretrained=start is None)
    if start:
        m.load_state_dict(torch.load(start, map_location="cpu"))
    m.to(dev)
    lr = 0.01 if start is None else 0.004
    m.min_size, m.max_size = (832,), 1280
    m.transform.min_size, m.transform.max_size = (832,), 1280
    dl = torch.utils.data.DataLoader(Screens(tr), batch_size=2, shuffle=True, num_workers=int(os.environ.get("DET_WORKERS", 2)), collate_fn=lambda b: tuple(zip(*b)))
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=lr, momentum=0.9, weight_decay=1e-4)
    t0, it, total = time.time(), 0, minutes * 60
    m.train()
    while time.time() - t0 < total:
        for imgs, tgts in dl:
            frac = (time.time() - t0) / total
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (it + 1) / 200) * (0.1 if frac > 0.8 else 1.0)
            loss = sum(m([i.to(dev) for i in imgs], [{k: v.to(dev) for k, v in t.items()} for t in tgts]).values())
            opt.zero_grad(); loss.backward(); opt.step()
            it += 1
            if it % 100 == 0:
                print(it, round(float(loss), 3), round(time.time() - t0), "s", flush=True)
            if time.time() - t0 > total:
                break
    # half precision: half the file (83 MB), the same controls on the held-out screens; loaded back as full precision
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, out)
    print("saved", out, it, "iterations", flush=True)


_model = None


def detect(img, weights, score_min=0.5, device=None):
    """Controls in a screenshot (H x W x 3 uint8): list of (bbox, type, score)."""
    global _model
    device = device or ("cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu")
    if _model is None:
        torch.set_num_threads(2)
        _model = build(pretrained=False)
        _model.load_state_dict(torch.load(weights, map_location="cpu"))
        _model.to(device).eval()
    with torch.no_grad():
        r = _model([torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255).to(device)])[0]
    keep = torchvision.ops.nms(r["boxes"], r["scores"], 0.6)       # across types
    out = []
    for i in keep.tolist():
        if float(r["scores"][i]) >= score_min:
            out.append(([round(float(v), 1) for v in r["boxes"][i]], TYPES[int(r["labels"][i]) - 1], float(r["scores"][i])))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)

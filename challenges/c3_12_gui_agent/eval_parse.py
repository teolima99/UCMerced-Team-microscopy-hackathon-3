"""Score parse_gui on held-out practice screens (layout seeds never used for training) with the kit's score_parse.
    python eval_parse.py SCREENS_DIR[,SCREENS_DIR2] [--cpu]
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.environ.get("MLM3", str(Path(__file__).resolve().parents[2] / "ext/MLM3_Challenges")))      # the kit
from mlm3.gui_agent import score_parse  # noqa: E402

import agent  # noqa: E402
import detector  # noqa: E402

held = sum((detector.split(d)[1] for d in sys.argv[1].split(",")), [])
rows = defaultdict(list)
for f in held:
    d = json.loads(f.read_text())
    img = np.asarray(Image.open(f.with_suffix(".png")).convert("RGB"))
    kind = "level %d " % d["level"] + d["gui"] + (" maximised" if f.stem.endswith("_max") else " as started")
    for name, pred in (("detector + OCR", agent.parse_image(img, device="cpu" if "--cpu" in sys.argv else None)),
                       ("OCR only (baseline)", agent.parse_baseline(img))):
        m = score_parse(pred, d["elements"])
        rows[(name, kind)].append(m); rows[(name, "level %d all" % d["level"])].append(m)
out = {}
for (name, kind), ms in sorted(rows.items()):
    out["%s | %s" % (name, kind)] = dict(n=len(ms), **{k: round(float(np.mean([m[k] for m in ms])), 3) for k in ("score", "f1", "precision", "recall", "type_acc", "label_acc")})
    print("%-22s %-18s" % (name, kind), out["%s | %s" % (name, kind)], flush=True)
Path("parse_heldout.json").write_text(json.dumps(out, indent=1))

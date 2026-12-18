"""Reference: EDMORE's hand-written AutoAligner, step "z" (objective to eucentric focus, vendor beam-tilt autofocus
with stage Z). Not one of our skills: it imports the twin's own package."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("EDMORE", Path(__file__).resolve().parents[3] / "ext" / "EDMORE")) / "vendor" / "talos-twin"))
SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "EDMORE AutoAligner, step z", "parameters": {}}


def run(m):
    from tem_twin3.autoalign import AutoAligner
    lines = []
    al = AutoAligner(m, log=lines.append)
    al.run(fix=True, steps=["z"])
    return {"results": {k: list(v) for k, v in al.results.items()}, "log": lines[-6:]}

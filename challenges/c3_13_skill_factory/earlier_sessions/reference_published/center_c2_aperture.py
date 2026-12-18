"""Reference: EDMORE's hand-written AutoAligner, step "beam" (beam shift + C2 aperture). Not one of our skills."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("EDMORE", Path(__file__).resolve().parents[3] / "ext" / "EDMORE")) / "vendor" / "talos-twin"))
SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "EDMORE AutoAligner, step beam", "parameters": {}}


def run(m):
    from tem_twin3.autoalign import AutoAligner
    lines = []
    al = AutoAligner(m, log=lines.append)
    al.run(fix=True, steps=["beam"])
    return {"results": {k: list(v) for k, v in al.results.items()}, "log": lines[-6:]}

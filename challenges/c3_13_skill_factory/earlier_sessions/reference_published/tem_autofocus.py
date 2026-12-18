"""Reference: the kit's hand-written example skill (contrast minimum), loaded from the kit, unchanged."""
import importlib.util
import os
from pathlib import Path

_f = Path(os.environ.get("MLM3_CHALLENGES", Path(__file__).resolve().parents[3] / "ext" / "MLM3_Challenges")) / "skill_factory/example_skills/tem_autofocus.py"
_s = importlib.util.spec_from_file_location("kit_example_autofocus", str(_f))
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
SKILL, run = _m.SKILL, _m.run

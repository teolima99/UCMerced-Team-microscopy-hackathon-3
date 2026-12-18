"""Writes prompts/card_<task>.md: the task as the kit states it, verbatim (docstring row, state preparation, check). No sentence of ours
except the three headings. Run once before the freeze."""
import re
from pathlib import Path
H = Path(__file__).resolve().parent
src = (H / "kit" / "skills.py").read_text()


def branch(fun, task):
    body = src[src.index("def %s(" % fun):]
    body = body[:body.index("\n\n\n")]
    parts = re.split(r"(?m)^(?=    if task == |    raise KeyError)", body)
    return next(p for p in parts if p.startswith('    if task == "%s"' % task)).rstrip()


def function(name):
    b = src[src.index("def %s(" % name):]
    return b[:b.index("\n\n\n")]


for t in ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]:
    row = next(l for l in src.splitlines() if l.startswith("| %s |" % t))
    head = [l for l in src.splitlines() if l.startswith("| task |")][0]
    helpers = [src[src.index("START_LEVEL = "):src.index("\n\n\ndef _reset_column")], function("_reset_column"), function("_base")] + ([function("_particles"), function("_aspect")] if t in ("find_particles", "raster_count") else []) + (
        [function("_frame_offset")] if t in ("find_particles", "raster_count") else [])
    (H / "prompts" / ("card_%s.md" % t)).write_text(
        "Task: %s\n\n%s\n%s\n%s\n\nHow the bench prepares it (`mlm3/skills.py`):\n```python\n%s\n\n\ndef prepare(m, task, seed):\n%s\n```\n\n"
        "How the bench checks it:\n```python\ndef check(m, task, params, truth, result):\n%s\n```\n"
        % (t, head, "|" + "---|" * 4, row, "\n\n\n".join(helpers), branch("prepare", t), branch("check", t)))

"""Development harness (not the scored test): one GUI kept open, functions tried one by one, screenshots saved.
    python dev.py GUI SEED LEVEL OUT_DIR task[:arg] ...
"""
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, os.environ.get("MLM3", str(Path(__file__).resolve().parents[2] / "ext/MLM3_Challenges")))      # the kit
from mlm3 import gui_agent as ga  # noqa: E402

import agent  # noqa: E402

gui, seed, level, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
procs = ga.start_twins([gui])
try:
    time.sleep(20)
    bench = ga.Bench(gui, ga.PLACEMENTS[seed % 3], True, "random", seed, level)
    chk = ga.Checker(bench)
    ga.prepare(chk)
    bench.screen.wait(3)
    info = {"instrument": bench.kind, "level": level}
    Image.fromarray(bench.screen.screenshot()).save(out / "00_start.png")
    for k, spec in enumerate(sys.argv[5:]):
        task, _, arg = spec.partition(":")
        before = chk.setup(task)
        t0 = time.time()
        try:
            if task == "parse_gui":
                res = agent.parse_gui(bench.screen, info)
                m = ga.score_parse(res, ga.gui_elements(bench))
                print(task, {a: round(b, 3) for a, b in m.items()}, flush=True)
                (out / "parse.json").write_text(json.dumps(dict(pred=res, truth=ga.gui_elements(bench))))
                continue
            fn = getattr(agent, task)
            res = fn(bench.screen, info, float(arg)) if arg else (fn(bench.screen, info, str(out)) if task == "store_image" else fn(bench.screen, info))
            err = None
        except Exception as ex:
            res, err = None, repr(ex)
        ok, note = chk.check(task, before, float(arg) if arg else None, res)
        print(task, arg, "->", ok, note, "| error", err, "| %.0f s" % (time.time() - t0), flush=True)
        Image.fromarray(bench.screen.screenshot()).save(out / ("%02d_%s.png" % (k + 1, task)))
    bench.close()
finally:
    for p in procs:
        p.terminate()

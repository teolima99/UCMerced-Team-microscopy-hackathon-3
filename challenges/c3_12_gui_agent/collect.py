"""Collect practice screens with their DOM truth (the kit's gui_elements) for training and scoring parse_gui.

The DOM is read here only to label practice screens, as the kit allows; the agent never reads it.
    python collect.py OUT_DIR GUI N_SCREENS FIRST_SEED [LEVEL]
Used for the weights in this folder (about 10 s per screen):
    python collect.py SCREENS sem 60 1000;  python collect.py SCREENS tem300 60 3000;  python collect.py SCREENS tem200 36 5000
    python collect.py SCREENS_L2 sem 40 6000 2;  python collect.py SCREENS_L2 tem300 40 7000 2;  python collect.py SCREENS_L2 tem200 40 8000 2
"""
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.environ.get("MLM3", str(Path(__file__).resolve().parents[2] / "ext/MLM3_Challenges")))      # the kit
from mlm3 import gui_agent as ga  # noqa: E402


def main(out, gui, n, seed0, level=1):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    procs = ga.start_twins([gui])
    rng = np.random.default_rng(seed0)
    try:
        bench = ga.Bench(gui, ga.PLACEMENTS[0], True, "random", seed0, level)
        chk = ga.Checker(bench)
        ga.prepare(chk)
        for i in range(n):
            seed = seed0 + i
            # the three test placements and random ones in between
            pl = ga.PLACEMENTS[i % 3] if i % 2 == 0 else (int(rng.integers(-290, 60)), int(rng.integers(0, 70)))
            ga._Desktop.html = (ga.DESKTOP % (pl[0], pl[1], ga.WINDOW[0], ga.WINDOW[1], "TEM twin (300 kV)" if gui == "tem300"
                                else "TEM twin (200 kV)" if gui == "tem200" else "SEM twin",
                                ga.gui_url(gui, "random", seed, level))).encode()
            bench.page.goto("http://127.0.0.1:%d/" % bench.httpd.server_address[1])
            bench.page.wait_for_timeout(7000)
            img = bench.screen.screenshot()
            truth = ga.gui_elements(bench)
            name = "%s_L%d_s%d" % (gui, level, seed)
            Image.fromarray(img).save(out / (name + ".png"))
            (out / (name + ".json")).write_text(json.dumps(dict(gui=gui, level=level, seed=seed, placement=pl, elements=truth)))
            print(name, len(truth), flush=True)
            if i % 2 == 0:                                   # the same GUI maximised: every panel on the screen
                bx = min(max(5, pl[0]) + 200, 1500)
                bench.screen.double_click(bx, pl[1] + 14)
                bench.page.wait_for_timeout(1500)
                Image.fromarray(bench.screen.screenshot()).save(out / (name + "_max.png"))
                (out / (name + "_max.json")).write_text(json.dumps(dict(gui=gui, level=level, seed=seed, placement=[0, 0],
                                                                        elements=ga.gui_elements(bench))))
        bench.close()
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 1)

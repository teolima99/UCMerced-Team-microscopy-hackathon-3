"""Scores two folders of procedures side by side: the same cases, in the same shuffled order, each case started at the same moment.

The kit's own `prepare` and `check` are used, and its score: passed / (1 + mean time / 300 s), mean of the five tasks. The run
time is part of that score, so two folders can only be compared if the computer is equally busy for both. Start one process per
folder, each with its own freshly started twin; before every case each process waits for the other one:

    python score_pair.py skills    other=reference first=701 seeds=30 &        # each in its own network namespace
    python score_pair.py reference other=skills    first=701 seeds=30

The order of the seeds is drawn once per task from a fixed random number. A failure with an error counts as failed. Every case is
written at once to log/pair_FOLDER_FIRST_SEEDS.jsonl; the file must not exist, so a set of cases cannot be scored twice."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORDER_SEED = 20261216


def order(tasks, first, seeds):
    rng = np.random.default_rng(ORDER_SEED)
    return [(t, int(s)) for t in tasks for s in rng.permutation(np.arange(first, first + seeds))]


if __name__ == "__main__":
    folder = sys.argv[1]
    a = dict(v.split("=") for v in sys.argv[2:])
    first, seeds = int(a["first"]), int(a["seeds"])
    name = lambda f: HERE / "log" / ("pair_%s_%d_%d.jsonl" % (f, first, seeds))
    ready = lambda f: HERE / "log" / ("pair_%s_%d_%d.ready" % (f, first, seeds))
    sys.path.insert(0, str(Path(os.environ.get("MLM3_CHALLENGES", HERE.parents[2] / "ext" / "MLM3_Challenges"))))
    from mlm3 import skills as S
    m, mods = S.connect(int(a.get("port", 7524))), S.load_skills(HERE.parent / folder)
    with name(folder).open("x") as out:
        for i, (task, seed) in enumerate(order(S.TASKS, first, seeds)):
            par, tru = S.prepare(m, task, seed)
            ready(folder).write_text(str(i))
            t0, alone = time.time(), False
            while "other" in a and not (ready(a["other"]).exists() and int(ready(a["other"]).read_text() or -1) >= i):
                time.sleep(0.05)
                if time.time() - t0 > 900:
                    alone = True
                    break
            load, t0 = os.getloadavg()[0], time.time()
            try:
                res, err = mods[task].run(m, **par), None
            except Exception as ex:
                res, err = {}, repr(ex)
            dt = time.time() - t0
            ok, det = S.check(m, task, par, tru, res)
            row = dict(task=task, seed=seed, ok=bool(ok), seconds=round(dt, 1), error=err, load=round(load, 1), alone=alone, params=par, **det)
            out.write(json.dumps(row, default=float) + "\n")
            out.flush()
            print(i, task, seed, "ok  " if ok else "FAIL", "%.1f s" % dt, json.dumps(det, default=float), err or "", flush=True)

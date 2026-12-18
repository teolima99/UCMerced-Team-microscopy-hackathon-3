"""Several starts, one after the other, by the rules of PLAN.md: round 1 = first start of every skill; later rounds = one new start of every skill.
    python series.py FIRST_ROUND LAST_ROUND
Stops at once if a start is paused (no credit, API limit, computer problem, STOP file)."""
import json
import subprocess
import sys
import time
from pathlib import Path
import money
H = Path(__file__).resolve().parent
S = H / "state"
TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
LAST_START, LAST_END = time.mktime((2026, 12, 17, 1, 0, 0, 0, 0, -1)), time.mktime((2026, 12, 17, 4, 0, 0, 0, 0, -1))
say = lambda t: (print(t, flush=True), open(S / "series.log", "a").write(time.strftime("%m-%d %H:%M:%S ") + t + "\n"))
led = lambda: money.Ledger(S / "ledger.jsonl", 100.0, {})
while subprocess.run(["pgrep", "-f", "factory/loop.py .*--paid"], stdout=subprocess.DEVNULL).returncode == 0:
    time.sleep(5)                                      # a start that is still running is finished first
for rnd in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    if rnd > 1:
        cost = [sum(led().spent(run="%s_run%d" % (t, k)) for t in TASKS) for k in range(1, rnd)]
        left = 100.0 - led().spent()
        if left < 1.5 * max(cost) or time.time() > LAST_START:
            say("no round %d: %.2f dollars left, dearest round %.2f, last new round allowed Dec 17 01:00" % (rnd, left, max(cost)))
            break
    # raster_count_run11 repeats raster_count_run3, which our own memory limit disturbed (PLAN.md, third change)
    # eucentric_height_run12 takes the place of eucentric_height_run4, aborted by a fault of the loop (PLAN.md, fourth change)
    for t, rnd in [(t, 12 if (t, rnd) == ("eucentric_height", 4) else rnd) for t in TASKS] + ([("raster_count", 11)] if rnd == 4 else []):
        d = S / ("%s_run%d" % (t, rnd))
        if (d / "END.json").exists():
            continue
        if time.time() >= LAST_END:
            say("%s: NOT STARTED (time)" % d.name)
            continue
        p = subprocess.Popen([sys.executable, str(H / "loop.py"), t, "--paid", "--start", str(rnd)], stdin=subprocess.DEVNULL, stdout=open(S / "console.log", "a"),
                             stderr=subprocess.STDOUT)
        try:
            rc = p.wait(LAST_END - time.time())
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()
            (d / "NOT_COMPLETED.json").write_text(json.dumps(dict(why="ended at 04:00 by the rule for time in PLAN.md", usd=round(led().spent(run=d.name), 3))))
            say("%s: NOT COMPLETED, ended at 04:00 (%.2f dollars)" % (d.name, led().spent(run=d.name)))
            continue
        if rc not in (0, 3):
            say("SERIES STOPPED at %s: the start is paused or the loop failed (exit %s)" % (d.name, rc))
            sys.exit(1)
        e = json.loads((d / "END.json").read_text())
        say("%s: %s, %d calls, %d tests, %.2f dollars (all %.2f)" % (d.name, "PASSED" if e["passed"] else "FAILED: " + e["why"][:120], e["calls"], e["tests"], e["usd_this_run"], led().spent()))
say("SERIES DONE")

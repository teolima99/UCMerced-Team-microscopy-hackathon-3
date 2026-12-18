"""The final score of PLAN.md, once. Kit 2286959, EDMORE aaf8d5f, a fresh simulator for each task and side, the kit's own evaluate().
 first starts (a failed start has no skill: 0), our skills, the simple references: seeds 13001-13030, the three sides at the same moment, task after task
 passed skills of the later starts: seeds 13001-13010, two at a time
    python scoring/final.py prepare | run | continue"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parents[1]; S = H / "state"; OUT = H / "results/score"; W = "factory/scoring"
HOST = os.environ.get("SANDBOX_HOST", "sandbox")
TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
ssh = lambda c: subprocess.run(["ssh", "-o", "ServerAliveInterval=20", HOST, c], stdin=subprocess.DEVNULL, capture_output=True, text=True)
passed = lambda t, k: (S / ("%s_run%d" % (t, k)) / "skills" / (t + ".py"))
jobs1, jobs2 = [], []                                  # (side, folder on the sandbox computer, task, first seed, number)
for t in TASKS:
    row = []
    if passed(t, 1).exists(): row.append(("first", "sets/score_first/skills", t, 13001, 30))
    row += [("ours", "sets/team/skills", t, 13001, 30), ("reference", "sets/team/reference", t, 13001, 30)]
    jobs1.append(row)
    for k in range(2, 13):
        if passed(t, k).exists(): jobs2.append(("run%d" % k, "sets/score_run%d/skills" % k, t, 13001, 10))
if sys.argv[1] == "prepare":
    for t in TASKS:
        for k in range(1, 13):
            if passed(t, k).exists():
                d = "%s/sets/score_%s/skills" % (W, "first" if k == 1 else "run%d" % k)
                ssh("mkdir -p " + d); subprocess.run(["rsync", "-a", str(passed(t, k)), HOST + ":%s/" % d], check=True)
    ssh("mkdir -p %s/score" % W)
    print("first:", [j[0] + " " + j[2] for r in jobs1 for j in r], "\nlater:", [j[0] + " " + j[2] for j in jobs2])
    print(ssh("cd %s && sha256sum sets/score_*/skills/*.py sets/team/*/*.py" % W).stdout)
else:
    assert not (OUT / "started").exists() or sys.argv[1] == "continue", "the final score is run once"      # continue: only what is missing after a stop for our fault
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "started").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    def one(j):
        side, folder, t, first, n = j
        if (OUT / ("%s__%s.json" % (side, t))).exists(): return
        if (OUT / ("%s__%s.json.oom" % (side, t))).exists():          # the invalid result stays in its own file on the sandbox computer
            (OUT / ("%s__%s.json.oom" % (side, t))).unlink(); ssh("cd %s/score && mv %s__%s.json.oom %s__%s.json.oom_seen" % (W, side, t, side, t))
        r = ssh("cd %s && bash side.sh %s %s %d %d $PWD/score/%s__%s.json" % (W, folder, t, first, n, side, t))
        subprocess.run(["rsync", "-a", HOST + ":%s/score/" % W, str(OUT) + "/"])
        if (OUT / ("%s__%s.json.oom" % (side, t))).exists():
            broken.append("%s %s: simulator ended by the memory limit" % (side, t))
        f = OUT / ("%s__%s.json" % (side, t)); a = json.loads(f.read_text()) if f.exists() else None
        print(time.strftime("%H:%M:%S"), side, t, "%d/%d %.0f s" % (sum(x["ok"] for x in a["runs"]), len(a["runs"]), a["mean_seconds"]) if a else "BROKEN " + r.stderr[-200:], flush=True)
        if a is None: broken.append("%s %s: no result" % (side, t))
    broken = []
    def room(n):                                        # 9 GB for each of our simulators (measured peak 8.1) and 16 GB left for the others on the machine
        while int(ssh("free -g | awk 'NR==2{print $7}'").stdout.strip() or 0) < 9 * n + 16: print("waiting for free memory", flush=True); time.sleep(60)
    for row in jobs1 + [jobs2[i:i + 2] for i in range(0, len(jobs2), 2)]:
        room(len(row))
        with ThreadPoolExecutor(3) as ex: list(ex.map(one, row))
        if broken: raise SystemExit("FINAL STOPPED, our fault and not a result: " + "; ".join(broken))
    (OUT / "ended").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n")); print("FINAL DONE")

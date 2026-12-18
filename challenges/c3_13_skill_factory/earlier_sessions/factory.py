"""Skill factory for challenge 3.13: the loop in which an LLM agent writes and repairs LLM-free microscope skills.

One turn of the loop = `test` (run a skill on development seeds with the kit's prepare/check, store what the skill
returned and what the ground truth says) -> `prompt` (the repair prompt for the agent: task card, current skill
source, the failures of this turn, the history of earlier turns) -> the agent edits skills/<task>.py and gives a
one-line note of what it changed -> next turn. `loop` chains the turns with any command-line agent.
`heldout` runs the kit's own scoring on seeds that no turn has seen and refuses to run twice on the same seeds.

    python factory.py test eucentric_height --note "first draft"         # one measured turn, logged
    python factory.py prompt eucentric_height                             # the repair prompt for the agent
    python factory.py loop eucentric_height --agent "my-agent --print" --turns 5   # unattended loop (tried only with a scripted stand-in)
    python factory.py heldout --first-seed 101 --seeds 8                  # final score, once
    python factory.py heldout --first-seed 101 --seeds 8 --folder reference   # the references on the same seeds
    python factory.py table                                               # summary per task from the logs
    python factory.py lint                                                # skills contain no LLM/network/twin.* use

Ground truth is used here (check, and the truth printed for the agent), never inside skills/.
"""
import argparse
import os
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parent / "skills"
LOG = HERE / "log" / "iterations.jsonl"
DEV_SEEDS = [1, 2, 3, 4, 5]
# the organisers' kit (github.com/christophys/MLM3_Challenges): set MLM3_CHALLENGES, default <repository>/ext/MLM3_Challenges
KIT = Path(os.environ.get("MLM3_CHALLENGES", Path(__file__).resolve().parents[3] / "ext" / "MLM3_Challenges"))
FORBIDDEN = [r"twin\.", r"metrics\(", r"\.truth\(", r"get_value\("]          # the twin's own calls and its truth
ALLOWED = {"os", "sys", "time", "importlib", "numpy", "scipy", "skimage", "cv2", "autoscript_tem_microscope_client", "_common"}
#          every other import is refused: no model, no network, no kit inside a skill


def kit():
    sys.path.insert(0, str(KIT))
    from mlm3 import skills as S
    return S


def lint():
    bad = []
    for f in sorted(SKILLS.glob("*.py")):
        code = "\n".join(l.split("#")[0] for l in f.read_text().splitlines())
        code = re.sub(r'"""(?:.|\n)*?"""', "", code)
        bad += ["%s: %s" % (f.name, p) for p in FORBIDDEN if re.search(p, code)]
        used = {w.split(".")[0] for w in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M)}
        bad += ["%s: import %s" % (f.name, w) for w in sorted(used - ALLOWED)]
    return bad


def history(task):
    if not LOG.exists():
        return []
    return [r for r in map(json.loads, LOG.read_text().splitlines()) if r["task"] == task]


def test(task, seeds, note, port):
    S = kit()
    m = S.connect(port)
    mod = S.load_skills(SKILLS)[task]
    runs = []
    for seed in seeds:
        params, truth = S.prepare(m, task, seed)
        t0 = time.time()
        try:
            out, err = mod.run(m, **params), None
        except Exception as ex:                                       # the agent must see the error text
            out, err = {}, repr(ex)
        dt = time.time() - t0
        ok, det = S.check(m, task, params, truth, out)
        ret = {k: v for k, v in (out or {}).items() if k != "positions_nm"}
        runs.append(dict(seed=seed, ok=bool(ok), seconds=round(dt, 1), error=err, check=det, returned=ret,
                         params=params))
        print("%-20s seed %d  %s  %.1f s  %s" % (task, seed, "ok  " if ok else "FAIL", dt, json.dumps(det, default=float)))
    rec = dict(task=task, turn=len(history(task)) + 1, note=note, seeds=list(seeds),
               pass_rate=sum(r["ok"] for r in runs) / len(runs), mean_seconds=sum(r["seconds"] for r in runs) / len(runs),
               runs=runs, lint=lint())
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    print("turn %d: pass rate %.2f, mean %.0f s" % (rec["turn"], rec["pass_rate"], rec["mean_seconds"]))
    return rec


def prompt(task):
    h = history(task)
    card = (HERE / "prompts" / "tasks" / (task + ".md")).read_text()
    src = (SKILLS / (task + ".py")).read_text() if (SKILLS / (task + ".py")).exists() else "(no skill yet)"
    past = "\n".join("turn %d (%s): pass %.2f, %.0f s" % (r["turn"], r["note"], r["pass_rate"], r["mean_seconds"]) for r in h)
    last = json.dumps(h[-1]["runs"], indent=1, default=float) if h else "(not run yet)"
    return ((HERE / "prompts" / "system.md").read_text() + "\n\n" + (HERE / "prompts" / "repair.md").read_text()
            .replace("{TASK_CARD}", card).replace("{SOURCE}", src).replace("{HISTORY}", past or "(none)")
            .replace("{LAST_RUNS}", last).replace("{COMMON}", (SKILLS / "_common.py").read_text()))


def loop(task, agent, turns, port):
    for _ in range(turns):
        rec = test(task, DEV_SEEDS, "loop", port) if not history(task) else history(task)[-1]
        if rec["pass_rate"] == 1.0 and not rec["lint"]:
            break
        subprocess.run(agent.split(), input=prompt(task), text=True, cwd=HERE, check=True)   # the agent edits skills/
        test(task, DEV_SEEDS, "after agent edit", port)


def heldout(first, n, port, tasks=None, folder=None):
    folder = Path(folder) if folder else SKILLS
    used = {s for r in map(json.loads, LOG.read_text().splitlines()) for s in r["seeds"]} if LOG.exists() else set()
    seeds = range(first, first + n)
    assert not used & set(seeds), "these seeds were used in development"
    out = HERE / "log" / ("heldout_%s_%d_%d.json" % (folder.name, first, n))
    assert not out.exists(), "held-out seeds already scored once: %s" % out
    assert folder != SKILLS or not lint(), lint()
    S = kit()
    r = S.evaluate(str(folder), seeds, tasks, port)
    out.write_text(json.dumps(r, indent=1, default=float))
    for t, v in r["tasks"].items():
        print("%-20s pass %.2f  mean %.0f s  score %.3f" % (t, v.get("success_rate", 0), v.get("mean_seconds", 0), v["score"]))
    print("score %.3f" % r["score"])


def table():
    """Summary per task, only from the logs: iterations.jsonl (logged runs), llm_calls.csv (every call of the agent
    sessions, assigned to a task by what it did) and the final scoring (seeds 701-730)."""
    import csv
    calls = list(csv.DictReader((HERE / "log" / "llm_calls.csv").open()))
    rows = [json.loads(v) for v in (HERE / "log" / "pair_skills_701_30.jsonl").read_text().splitlines()]
    final = [{t: {"runs": [r for r in rows if r["task"] == t]} for t in {r["task"] for r in rows}}]
    total = lambda rows, k: sum(int(r[k]) for r in rows)
    print("| Task | Logged runs (failed) | LLM calls | Output tokens | Twin time in logged runs | Last development run | Final seeds 701-730 |")
    print("|---|---|---|---|---|---|---|")
    for t in ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count",
              "shared", "scoring and write-up"]:
        h, c, f = history(t), [r for r in calls if r["task"] == t], [x.get(t, {}).get("runs", []) for x in final]
        n = lambda runs: "%d/%d" % (sum(r["ok"] for r in runs), len(runs)) if runs else "-"
        print("| %s | %s | %d | %d | %s | %s | %s |" % (
            t, "%d (%d)" % (len(h), sum(r["pass_rate"] < 1 for r in h)) if h else "-", len(c), total(c, "output_tokens"),
            "%.0f s" % sum(x["seconds"] for r in h for x in r["runs"]) if h else "-", n(h[-1]["runs"] if h else []), ", ".join(n(x) for x in f)))
    print("\nAll: %d calls, %d new input tokens, %d input tokens read from cache, %d output tokens." % (
        len(calls), total(calls, "input_tokens_new"), total(calls, "input_tokens_cached"), total(calls, "output_tokens")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "prompt", "loop", "heldout", "table", "lint"])
    ap.add_argument("task", nargs="?")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--first-seed", type=int, default=101)
    ap.add_argument("--note", default="")
    ap.add_argument("--agent", help='loop: command of a coding agent that reads the prompt on stdin and edits skills/, e.g. "my-agent --print"')
    ap.add_argument("--turns", type=int, default=5)
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--folder", help="heldout: another folder of skills (the references)")
    a = ap.parse_args()
    if a.cmd == "test":
        test(a.task, a.seeds or DEV_SEEDS, a.note, a.port)
    elif a.cmd == "prompt":
        print(prompt(a.task))
    elif a.cmd == "loop":
        if not a.agent:
            ap.error("loop needs --agent")
        loop(a.task, a.agent, a.turns, a.port)
    elif a.cmd == "heldout":
        heldout(a.first_seed, (a.seeds or [10])[0], a.port, [a.task] if a.task else None, a.folder)
    elif a.cmd == "table":
        table()
    else:
        print(lint() or "clean")

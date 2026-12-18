"""The unattended loop of challenge 3.13: a language model writes one microscope skill, starting from nothing.

    python loop.py tem_autofocus --paid            # new run, or the unfinished run of this skill is continued
    python loop.py tem_autofocus --fake URL KEYFILE STATE    # rehearsal against a local stand-in of the API

This program runs outside the sandbox and is the only one that reads the key. The model's code runs only in box/ on another computer (ssh), without
network, home folder or environment. A file named STOP in the state folder ends the run before the next call."""
import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

import model_api
import money
from lint import lint

H = Path(__file__).resolve().parent
KEYFILE = Path(os.environ.get("MODEL_KEYFILE", H / "key.env"))      # one line MODEL_API_KEY=...; never in the repository
HOST = os.environ.get("SANDBOX_HOST", "sandbox")               # ssh name of the computer with the simulator
SECRET = []
SANDBOX = (subprocess.run(["ssh", "-G", HOST], capture_output=True, text=True).stdout.split("hostname ")[1].split()[0], 22)


class Stop(Exception):
    """the run stops here, with this message, and can be continued"""


class End(Stop):
    """the run is finished for good"""


def clean(text):
    for s in SECRET:
        text = text.replace(s, "[KEY]")
    return text


def say(*a):
    t = clean(time.strftime("%m-%d %H:%M:%S ") + " ".join(map(str, a)))
    print(t, flush=True)
    if LOGFILE:
        with open(LOGFILE, "a") as f:
            f.write(t + "\n")


LOGFILE = None
sys.excepthook = lambda t, v, tb: say("UNEXPECTED ERROR\n" + "".join(traceback.format_exception(t, v, tb)))


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(clean(obj if isinstance(obj, str) else json.dumps(obj, indent=1)))
    os.replace(tmp, path)


def read_key(path):
    try:
        text = Path(path).read_text()
    except OSError as ex:
        raise Stop("key file not readable: %s" % type(ex).__name__)
    m = re.search(r"(?m)^\s*(?:export\s+)?MODEL_API_KEY\s*=\s*[\"']?([^\s\"'#]+)", text)
    if not m:
        raise Stop("no MODEL_API_KEY line in the key file")
    SECRET.append(m[1])
    return m[1]


# ---------------------------------------------------------------- the sandbox on the other computer
OUTAGE_TRIES = 360                                     # 360 x 30 s = 3 hours


def online(host, port, what):
    """waits while this computer has no connection; an outage is never the model's fault and the model is told nothing"""
    for k in range(OUTAGE_TRIES):
        if (H / "state" / "STOP").exists():
            raise Stop("STOP file found")
        try:
            socket.create_connection((host, port), 10).close()
            if k:
                say("connection to %s is back after %d tries" % (what, k))
            return
        except OSError as ex:
            if k % 20 == 0:
                say("no connection to %s (%s): waiting" % (what, type(ex).__name__))
            time.sleep(30)
    raise Stop("no connection to %s for 3 hours" % what)


EXT = "ext"
VERSION = []


def box(req):
    """one job; a failure of ssh or of the simulator's start is ours, not the model's: tried three times, then the run stops"""
    why, k, lost = "", 0, 0
    while k < 3:
        if k or lost:
            time.sleep(30)
        online(*SANDBOX, "the sandbox computer")
        n = len(req.get("seeds") or [1])
        try:
            p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6", HOST,
                                "bash factory/sandbox/box.sh " + EXT], input=json.dumps(req), text=True, capture_output=True,
                               timeout=400 + n * 90 + req["timeout"] * 2 + (n * 150 if n > 1 else 0),
                               env={k: os.environ[k] for k in ("PATH", "HOME", "SSH_AUTH_SOCK") if k in os.environ})
            if p.returncode == 255 and not p.stdout.strip():             # ssh itself failed: the connection, not the job
                lost += 1
                say("box: connection lost, job repeated (%d)" % lost)
                if lost > 60:
                    raise Stop("the connection to the sandbox computer is lost again and again")
                continue
            a = json.loads(p.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError) as ex:
            why = "%s %s" % (type(ex).__name__, p.stderr[-300:] if "p" in dir() else "")
            k += 1
            say("box: no answer (%s), try %d of 3" % (why, k))
            continue
        if "infra" in a:
            why = a["infra"] + " " + a.get("log", "")[-300:]
            say("box:", why)
            k += 1
            continue
        if VERSION and a.get("version") != VERSION:
            raise Stop("wrong version of kit or simulator: %s" % a.get("version"))
        return a
    raise Stop("the sandbox computer does not work: " + why)


def png(im):
    h, w = im["shape"]
    raw = base64.b64decode(im["data"])
    if not (0 < h <= 1024 and 0 < w <= 1024 and len(raw) == h * w):
        return None
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    rows = b"".join(b"\0" + raw[i * w:(i + 1) * w] for i in range(h))
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + ch(b"IDAT", zlib.compress(rows, 9)) + ch(b"IEND", b"")


def short(v, n):
    t = v if isinstance(v, str) else json.dumps(v)
    return t if len(t) <= n else t[:n // 2] + " ...[%d characters cut]... " % (len(t) - n) + t[-n // 2:]


def cases(res, label):
    """the result of the kit's check, case by case, without the seed numbers"""
    out = []
    for i, r in enumerate(res["runs"]):
        log = r.get("log") or {}
        row = {label: i + 1, "passed": r["ok"], "seconds": r["seconds"],
               "check": {k: v for k, v in r.items() if k not in ("seed", "ok", "seconds", "error", "log")}}
        if log.get("params"):
            row["params"] = log["params"]
        row["returned"] = short(log.get("returned"), 1500)
        if log.get("stdout"):
            row["printed"] = log["stdout"][-1500:]
        if log.get("error") or r["error"]:
            row["error"] = short(log.get("error") or r["error"], 2000)
        out.append(json.dumps(row))
    return "\n".join(out)


TOOLS = [
    {"name": "run_experiment", "description": "Run code on the simulated microscope, prepared for one development case. Returns what it prints and up to 3 pictures.",
     "arguments": {"type": "object", "additionalProperties": False, "required": ["case", "code"], "properties": {
         "case": {"type": "integer", "enum": [1, 2, 3, 4, 5]}, "code": {"type": "string"}}}},
    {"name": "test_skill", "description": "Run the complete skill file on the five development cases with the organisers' bench; if all pass, on ten unseen cases.",
     "arguments": {"type": "object", "additionalProperties": False, "required": ["code", "note"], "properties": {
         "code": {"type": "string"}, "note": {"type": "string"}}}}]


class Run:
    def __init__(self, task, cfg, state, key, url, number=None):
        self.task, self.cfg, self.state, self.key, self.url = task, cfg, state, key, url
        self.remote = url.startswith("https")
        self.money = money.Ledger(state / "ledger.jsonl", cfg["limit_total_usd"], cfg["limit_skill_usd"])
        old = sorted(d for d in state.glob(task + "_run*") if not (d / "END.json").exists())
        if number:
            self.dir = state / ("%s_run%d" % (task, number))
            if (self.dir / "END.json").exists():
                raise Stop("start %d has ended already" % number)
            (self.dir / "jobs").mkdir(parents=True, exist_ok=True)
        elif old:
            self.dir = old[-1]
        else:
            self.dir = state / ("%s_run%d" % (task, len(list(state.glob(task + "_run*"))) + 1))
            (self.dir / "jobs").mkdir(parents=True)
        self.file = self.dir / "conversation.json"
        self.s = json.loads(self.file.read_text()) if self.file.exists() else dict(
            started=time.strftime("%Y-%m-%d %H:%M:%S"), messages=[], calls=0, tests=0, experiments=0, gates=0, silent=0, last_total=0, box_seconds=0, jobs=[],
            passed=False)
        system = (H / "prompts" / "system.md").read_text().replace("{TESTS}", str(cfg["max_tests"])).replace("{EXPERIMENTS}", str(cfg["max_experiments"]))
        kit = (H / "kit" / "README.md").read_text()
        self.system = system + "\n\n<organisers_description>\n" + kit + "\n</organisers_description>"
        card = (H / "prompts" / ("card_%s.md" % task)).read_text()
        sha = hashlib.sha256(json.dumps([self.system, TOOLS, card, {k: v for k, v in cfg.items() if not k.startswith("limit_")}]).encode()).hexdigest()
        if not self.s["messages"]:
            self.s["prompt_sha256"] = sha
            self.s["messages"] = [{"role": "user", "content": [{"type": "text", "text": card}]}]
            save(self.dir / "system_prompt.txt", self.system)
            self.keep()
        elif self.s["prompt_sha256"] != sha:
            raise Stop("prompts or settings changed since this run began: it cannot be continued")

    def keep(self):
        save(self.file, self.s)

    # ------------------------------------------------------------ one call of the model
    def worst(self):
        """upper bound: all input at the dearest input price, new text at one token per byte, each picture at 5000 tokens, full output"""
        new, i, messages = 0, len(self.s["messages"]), self.s["messages"]
        while i and messages[i - 1]["role"] == "user":
            i -= 1
            for b in messages[i]["content"]:
                for c in (b["content"] if b["type"] == "answer" else [b]):
                    new += 5000 if c["type"] == "picture" else len(c["text"].encode()) + 100
        if not self.s["last_total"]:
            new += len(json.dumps([self.system, TOOLS]).encode())
        return ((self.s["last_total"] + new + 3000) * model_api.PRICE["input"] + self.cfg["max_tokens"] * model_api.PRICE["output"]) / 1e6

    def call(self):
        c = self.cfg
        for k in range(6):
            if (self.state / "STOP").exists():
                raise Stop("STOP file found")
            if self.s["calls"] >= c["max_calls"]:
                raise End("limit of %d calls reached" % c["max_calls"])
            if self.remote:
                online(c["model_address"], 443, "the model's server")
            worst = self.worst()
            now = self.money.spent(run=self.dir.name)
            if now + worst > c.get("limit_start_usd", 1e9):
                raise End("limit of %.0f dollars for one start reached: spent %.2f + worst case of the next call %.2f" % (c["limit_start_usd"], now, worst))
            i = self.money.reserve(self.task, self.dir.name, worst)
            t = time.time()
            try:
                msg = model_api.send(c, self.key, self.url, self.system, TOOLS, self.s["messages"])
                break
            except model_api.Refused as ex:
                self.money.settle(i, self.task, self.dir.name, 0.0, error="refused")
                raise Stop("the model's server does not take the request: %s" % short(str(ex), 500))
            except model_api.NotSent:
                self.money.settle(i, self.task, self.dir.name, 0.0, error="not sent")
                say("no connection, call not sent")
            except model_api.Broken as ex:
                say("connection problem, call counted at its worst case %.2f: %s" % (worst, short(repr(ex), 300)))
            time.sleep(min(30 * 2 ** k, 300))
        else:
            raise Stop("the model's server did not answer in 6 tries")
        usd, u = msg["usd"], msg["tokens"]
        self.s["calls"] += 1
        self.s["last_total"] = sum(u.values())
        self.money.settle(i, self.task, self.dir.name, usd, tokens=u, seconds=round(time.time() - t, 1), ended=msg["ended"])
        if usd > worst:
            raise Stop("a call cost more than its computed worst case (%.3f > %.3f): the bound is wrong" % (usd, worst))
        self.s["messages"].append({"role": "model", "content": msg["content"]})
        self.s["ended"] = msg["ended"]
        self.keep()
        say("call %d: %s, %.0f s, %s, %.3f dollars; skill %.2f, all %.2f" % (self.s["calls"], msg["ended"], time.time() - t,
            " ".join("%s %d" % v for v in u.items()), usd, self.money.spent(self.task), self.money.spent()))
        if msg["ended"] == "refused":
            raise End("the model refused")

    # ------------------------------------------------------------ the two tools
    def job(self, kind, code, **req):
        n = len(self.s["jobs"]) + 1
        name = "%03d_%s" % (n, kind)
        save(self.dir / "jobs" / (name + ".py"), code)
        t = time.time()
        a = box(dict(code=code, task=self.task, **req))
        save(self.dir / "jobs" / (name + ".json"), a)
        self.s["box_seconds"] += round(time.time() - t)
        self.s["jobs"].append(dict(n=n, kind=kind, call=self.s["calls"], seconds=round(time.time() - t)))
        return a

    def experiment(self, inp):
        if self.s["experiments"] >= self.cfg["max_experiments"]:
            return "not run: no experiments left. Use test_skill.", True
        self.s["experiments"] += 1
        a = self.job("experiment", inp["code"], mode="experiment", seed=self.cfg["dev_seeds"][inp["case"] - 1], timeout=self.cfg["experiment_seconds"])
        left = "\n(experiments left: %d)" % (self.cfg["max_experiments"] - self.s["experiments"])
        if "crash" in a:
            return "the simulator stopped answering during this run:\n" + a["crash"][-800:] + left, True
        r, out = a["result"], []
        text = ("printed:\n" + r["stdout"] if r["stdout"].strip() else "nothing printed") + ("\nerror:\n" + r["error"] if r["error"] else "") + left
        for im in r["images"][:3]:
            p = png(im)
            if p:
                out += [{"type": "text", "text": "picture: " + str(im["title"])[:200]},
                        {"type": "picture", "png": base64.b64encode(p).decode()}]
        return [{"type": "text", "text": text}] + out, bool(r["error"]) and not out          # no pictures in an answer marked as failed (the model's server refuses it); the text says it

    def test(self, inp):
        code, c = inp["code"], self.cfg
        if self.s["tests"] >= c["max_tests"]:
            raise End("limit of %d tests reached" % c["max_tests"])
        self.s["tests"] += 1
        row = dict(test=self.s["tests"], note=short(inp["note"], 500), sha256=hashlib.sha256(code.encode()).hexdigest())
        self.s.setdefault("rounds", []).append(row)
        left = "\n(tests left: %d)" % (c["max_tests"] - self.s["tests"])
        bad = lint(code, self.task)
        if bad:
            row["refused"] = bad
            save(self.dir / "jobs" / ("test%02d_refused.py" % self.s["tests"]), code)
            say("test %d: refused, %s" % (row["test"], bad))
            return "not run, the automatic check refuses the file:\n- " + "\n- ".join(bad) + left, True
        a = self.job("dev", code, mode="test", seeds=c["dev_seeds"], timeout=c["run_seconds"])
        if "crash" in a:
            row["dev"] = "crash"
            return "the simulator stopped answering during this test:\n" + a["crash"][-800:] + left, True
        res = a["result"]
        k = sum(r["ok"] for r in res["runs"])
        row["dev"] = "%d/5" % k
        text = "development cases: %d of 5 passed, mean %.0f s\n%s" % (k, res["mean_seconds"], cases(res, "case"))
        say("test %d: development %d of 5, mean %.0f s | %s" % (row["test"], k, res["mean_seconds"], row["note"][:200]))
        if k < 5:
            return text + left, False
        if self.s["gates"] >= len(c["gate_blocks"]):
            raise End("all blocks of unseen cases are used")
        lo, hi = c["gate_blocks"][self.s["gates"]]
        self.s["gates"] += 1
        g = self.job("gate", code, mode="test", seeds=list(range(lo, hi + 1)), timeout=c["run_seconds"])
        if "crash" in g:
            row["gate"] = "crash"
            return text + "\n\nthe simulator stopped answering during the unseen cases:\n" + g["crash"][-800:] + left, True
        res = g["result"]
        k, n = sum(r["ok"] for r in res["runs"]), len(res["runs"])
        row["gate"], row["gate_seconds"] = "%d/%d" % (k, n), round(res["mean_seconds"], 1)
        say("test %d: gate %d of %d, mean %.0f s" % (row["test"], k, n, res["mean_seconds"]))
        if k == n:
            self.s["passed"] = True
            (self.dir / "skills").mkdir(exist_ok=True)
            save(self.dir / "skills" / (self.task + ".py"), code)
        return text + "\n\nunseen cases: %d of %d passed, mean %.0f s\n%s" % (k, n, res["mean_seconds"], cases(res, "unseen case")) + left, False

    def answer(self):
        """the reply to the model's last message"""
        last = self.s["messages"][-1]["content"]
        uses = [b for b in last if b["type"] == "call"]
        if self.s.get("ended") == "cut":
            say("answer cut at the output limit")
            text = "Your answer was cut at the output limit of %d tokens; nothing was run. Answer again, shorter." % self.cfg["max_tokens"]
            return [{"type": "answer", "id": b["id"], "failed": True, "content": [{"type": "text", "text": text}]} for b in uses] or [
                {"type": "text", "text": text}]
        if not uses:
            self.s["silent"] += 1
            if self.s["silent"] > self.cfg["max_silent_turns"]:
                raise End("the model gave up: %d answers without a tool call" % self.s["silent"])
            return [{"type": "text", "text": "The skill has not passed yet. Continue with one of the two tools."}]
        out = []
        for b in uses:
            i = b["arguments"] if isinstance(b["arguments"], dict) else {}      # counters are saved with the answer: a job cut short by a restart is done again
            if b["name"] == "run_experiment" and i.get("case") in (1, 2, 3, 4, 5) and isinstance(i.get("code"), str):
                content, err = self.experiment(i)
            elif b["name"] == "test_skill" and isinstance(i.get("code"), str) and isinstance(i.get("note"), str):
                content, err = self.test(i)
            else:
                content, err = "invalid tool call", True
            out.append({"type": "answer", "id": b["id"], "failed": err,
                        "content": [{"type": "text", "text": content}] if isinstance(content, str) else content})
        return out

    def go(self):
        while True:
            if self.s["messages"][-1]["role"] == "model":
                reply = self.answer()
                self.s["messages"].append({"role": "user", "content": reply})
                self.keep()
                if self.s["passed"]:
                    raise End("PASSED: all unseen cases passed")
            self.call()

    def end(self, why, final):
        rows = [r for r in self.money.rows if r["run"] == self.dir.name and r.get("tokens")]
        total = {k: sum(r["tokens"][k] for r in rows) for k in ("input", "output")}
        d = dict(why=why, passed=self.s["passed"], calls=self.s["calls"], tests=self.s["tests"], experiments=self.s["experiments"], gates=self.s["gates"],
                 tokens=total, usd_this_run=round(self.money.spent(run=self.dir.name), 3), usd_skill=round(self.money.spent(self.task), 3), usd_all=round(self.money.spent(), 3),
                 model_seconds=round(sum(r["seconds"] for r in rows)), simulator_seconds=self.s["box_seconds"], started=self.s["started"],
                 ended=time.strftime("%Y-%m-%d %H:%M:%S"), rounds=self.s.get("rounds", []))
        save(self.dir / ("END.json" if final else "PAUSED.json"), d)
        say(("ENDED: " if final else "PAUSED (start the same command to continue): ") + why)
        say(json.dumps({k: v for k, v in d.items() if k not in ("rounds", "why")}))


def main():
    global LOGFILE, EXT, VERSION
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--paid", action="store_true")
    ap.add_argument("--fake", nargs=3, metavar=("URL", "KEYFILE", "STATE"))
    ap.add_argument("--start", type=int, help="number of the start (folder <task>_run<number>)")
    ap.add_argument("--config", default=str(H / "config.json"))
    a = ap.parse_args()
    if bool(a.paid) == bool(a.fake):
        ap.error("give --paid or --fake")
    cfg = json.loads(Path(a.config).read_text())
    EXT, VERSION = cfg.get("simulator_folder", "ext"), cfg.get("versions", [])
    state = H / "state" if a.paid else Path(a.fake[2])
    state.mkdir(parents=True, exist_ok=True)
    LOGFILE = state / "loop.log"
    if a.fake and not a.fake[0].startswith("http://127.0.0.1:"):
        ap.error("the stand-in must be on this computer")
    lock = open(state / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say("another loop is running")
        return 1
    r = None
    try:
        key = read_key(KEYFILE if a.paid else a.fake[1])
        r = Run(a.task, cfg, state, key, "https://" + cfg["model_address"] if a.paid else a.fake[0], a.start)
        say("start: %s, spent so far %.2f (skill) %.2f (all)" % (r.dir.name, r.money.spent(a.task), r.money.spent()))
        r.go()
    except (Stop, money.Limit) as ex:
        why = str(ex)
        if r is None:
            say("STOPPED: " + why)
            return 2
        final = isinstance(ex, End)
        r.keep()
        r.end(why, final)
        return 0 if r.s["passed"] else 3 if final else 2


if __name__ == "__main__":
    sys.exit(main())

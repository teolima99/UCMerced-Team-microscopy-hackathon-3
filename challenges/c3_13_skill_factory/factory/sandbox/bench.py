"""Trusted side of one job: the kit's own prepare / check / evaluate, the model's code only in the child sandbox.
The kit's evaluate() is used unchanged: the skill folder it gets holds one stub whose run() starts the sandbox."""
import contextlib
import io
import json
import os
import resource
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

R, PY, W = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
req = json.load(sys.stdin)
CAP_OUT, CAP_ANS = 12000, 4_000_000


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))


def sandbox(code, mode, params, timeout, connect=True):
    """run the model's code; returns dict(error, returned, seconds, images, stdout, timeout)"""
    work = R / "work"
    work.mkdir(exist_ok=True)
    (work / "code.py").write_text(code)
    (work / "job.json").write_text(json.dumps(dict(mode=mode, params=params, connect=connect, max_images=3)))
    r, w = os.pipe()
    cmd = ["bwrap", "--die-with-parent", "--new-session", "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
           "--hostname", "sandbox", "--cap-drop", "ALL", "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/lib64", "/usr/lib64",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--ro-bind", PY, "/opt/python",
           "--ro-bind", str(W / "childsite"), "/opt/site", "--ro-bind", str(W / "sandbox" / "child.py"), "/opt/child.py",
           "--ro-bind", str(work), "/work", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--remount-ro", "/", "--chdir", "/tmp", "--clearenv",
           "--setenv", "HOME", "/tmp", "--setenv", "PYTHONPATH", "/opt/site", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
           "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OUT_FD", str(w),
           "/opt/python/bin/python3.12", "-u", "/opt/child.py"]
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=(w,),
                         preexec_fn=limits, env={"PATH": "/usr/bin:/bin"})
    os.close(w)
    got = {"out": b"", "ans": b""}

    def drain(f, key, cap, tail):
        while True:
            b = f.read1(65536) if hasattr(f, "read1") else f.read(65536)
            if not b:
                return
            got[key] = (got[key] + b)[-cap:] if tail else (got[key] + b)[:cap + 1]
    ts = [threading.Thread(target=drain, args=(p.stdout, "out", CAP_OUT, True), daemon=True),
          threading.Thread(target=drain, args=(os.fdopen(r, "rb"), "ans", CAP_ANS, False), daemon=True)]
    [t.start() for t in ts]
    late = False
    try:
        p.wait(timeout)
    except subprocess.TimeoutExpired:
        late = True
        p.kill()
        p.wait()
    [t.join(5) for t in ts]
    out = got["out"].decode(errors="replace")
    try:
        a = json.loads(got["ans"])
        a = dict(error=a.get("error"), returned=a.get("returned"), seconds=a.get("seconds"), images=a.get("images") or [])
    except Exception:
        a = dict(error="stopped: no answer after the time limit of %d s" % timeout if late else
                 "the process ended without an answer (exit code %s)" % p.returncode, returned=None, seconds=None, images=[])
    a.update(stdout=out, timeout=late)
    return a


def kit():
    sys.path.insert(0, os.environ["MLM3_CHALLENGES"])
    from mlm3 import skills as S
    return S


def test():
    """the kit's evaluate() on the given seeds"""
    S = kit()
    import builtins
    log = builtins._factory_runs = []
    late = []

    def call(m, params):
        if late:
            log.append(dict(params=params, error="not run: an earlier case passed the time limit", returned=None, stdout=""))
            raise RuntimeError("not run: an earlier case passed the time limit")
        a = sandbox(req["code"], "skill", params, req["timeout"])
        log.append(dict(params=params, **{k: a[k] for k in ("error", "returned", "stdout", "seconds")}))
        if a["timeout"]:
            late.append(1)
        if a["error"]:
            raise RuntimeError(a["error"].strip().splitlines()[-1][:300])
        return a["returned"] if isinstance(a["returned"], dict) else {}
    builtins._factory_call = call
    folder = R / "skills"
    folder.mkdir()
    (folder / "stub.py").write_text("import builtins\nSKILL = {'name': %r, 'task': %r}\ndef run(m, **p):\n    return builtins._factory_call(m, p)\n"
                                    % (req["task"], req["task"]))
    res = S.evaluate(str(folder), req["seeds"], [req["task"]], log=lambda *a: None)["tasks"][req["task"]]
    for r, l in zip(res["runs"], log):
        r["log"] = l
    return res


def experiment():
    S = kit()
    params = {}
    if req.get("seed") is not None:
        m = S.connect()
        params, _ = S.prepare(m, req["task"], req["seed"])
        with contextlib.suppress(Exception):
            m.disconnect()
    return sandbox(req["code"], "experiment", params, req["timeout"], connect=req.get("seed") is not None)


real, sys.stdout = sys.stdout, io.StringIO()          # nothing but the answer on stdout
t0, load0 = time.time(), os.getloadavg()[0]
try:
    ans = dict(ok=True, result=dict(test=test, experiment=experiment)[req["mode"]]())
except Exception:
    log = R / "twin.log"
    ans = dict(crash=traceback.format_exc()[-3000:], twin_log=log.read_text()[-1500:] if log.exists() else "")
ans["box_seconds"] = round(time.time() - t0, 1)
ans["version"] = [subprocess.run(["git", "-C", os.environ[v], "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
                  for v in ("MLM3_CHALLENGES", "EDMORE")]
ans["machine_load"] = [round(load0, 1), round(os.getloadavg()[0], 1)]          # for our log only, the model does not get it
txt = json.dumps(ans, default=float).replace(str(Path.home()), "~").replace(Path.home().name, "user")
real.write(txt + "\n")
real.flush()
os._exit(0)

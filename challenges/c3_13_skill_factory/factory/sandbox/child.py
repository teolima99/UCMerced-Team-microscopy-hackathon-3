"""Runs the model's code inside the sandbox. Started by bench.py; the answer goes to file descriptor OUT_FD as JSON.
mode "skill": import /work/code.py, call run(microscope, **params); the simulator's own calls (get_value) raise an error.
mode "experiment": execute /work/code.py with `microscope`, `params` and `show(image, title)` defined."""
import base64
import contextlib
import io
import json
import os
import sys
import time
import traceback

import numpy as np

job = json.load(open("/work/job.json"))
out = os.fdopen(int(os.environ.pop("OUT_FD")), "w")
images = []


def show(image, title=""):
    """grey image for the answer, at most 512 px on the long side, stretched between its 1 % and 99 % values"""
    a = np.asarray(image, dtype=float)
    if a.ndim != 2 or len(images) >= job["max_images"]:
        print("show: ignored (needs a 2-D array; at most %d images)" % job["max_images"])
        return
    k = int(np.ceil(max(a.shape) / 512))
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    a = np.nan_to_num(a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3)))
    lo, hi = np.percentile(a, [1, 99])
    a = (np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
    images.append(dict(title=str(title)[:200], shape=list(a.shape), data=base64.b64encode(a.tobytes()).decode()))


def plain(v, depth=0):
    if isinstance(v, (str, bool, int, float, type(None))):
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return plain(v.tolist(), depth)
    if depth < 6 and isinstance(v, dict):
        return {str(k): plain(x, depth + 1) for k, x in v.items()}
    if depth < 6 and isinstance(v, (list, tuple, set)):
        return [plain(x, depth + 1) for x in v]
    return repr(v)[:300]


ans = dict(error=None, returned=None, seconds=None)
m = None
try:
    if job["connect"]:
        from autoscript_tem_microscope_client import TemMicroscopeClient
        m = TemMicroscopeClient()
        with contextlib.redirect_stdout(io.StringIO()):
            m.connect("127.0.0.1", 7524)
    code = open("/work/code.py").read()
    if job["mode"] == "skill":
        import importlib.util
        if m is not None:
            def refuse(self, *a, **k):
                raise PermissionError("simulator-only call (get_value) inside a skill")
            type(m.service.autoscript.server.configuration).get_value = refuse
        spec = importlib.util.spec_from_file_location("skill", "/work/code.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        t = time.time()
        r = mod.run(m, **job["params"])
        ans["seconds"] = round(time.time() - t, 1)
        ans["returned"] = plain(r)
    else:
        t = time.time()
        exec(compile(code, "/work/code.py", "exec"), {"__name__": "__main__", "microscope": m, "params": job["params"], "show": show})
        ans["seconds"] = round(time.time() - t, 1)
except BaseException:
    ans["error"] = traceback.format_exc()[-3500:]
ans["images"] = images
sys.stdout.flush()
out.write(json.dumps(ans))
out.flush()
os._exit(0)

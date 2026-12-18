"""Connection to the AFM twin and what one scan line tells. The key comes only from the variable AFM_TWIN_KEY and is never printed; AFM_TWIN_URL is needed only for another address."""
import copy, os, time
import numpy as np
import requests
try: from afm_client import Twin, TwinError
except ImportError: Twin, TwinError = object, RuntimeError      # without Asylum's client the saved results can still be read; connect() needs it


class Patient(Twin):
    """Repeats a request when the connection drops or the server is busy. A request that starts a run or a line and then times out is NOT repeated (it may have been
    done): the caller starts that case again, after free()."""
    def _call(self, method, path, json=None, params=None, timeout=None, raw=False):
        for k in range(7):
            wait = (timeout or (20 if method == "GET" else self.timeout)) * 1.6 ** k          # a hung read is dropped early and asked again
            try: return super()._call(method, path, json=json, params=params, timeout=wait, raw=raw)
            except (requests.ConnectionError, requests.Timeout, TwinError) as e:
                once = method == "POST" and (path.endswith("/next") or path in ("/api/runs", "/api/batches")) and not isinstance(e, requests.ConnectTimeout)
                if k == 6 or (isinstance(e, TwinError) and str(e)[:3] not in ("502", "503", "504")) or (once and not isinstance(e, TwinError)): raise
                time.sleep(min(60, 2 * 2 ** k))

    def free(self):
        """Stops whatever run of ours is still going: only one may run per account."""
        for r in self.runs():
            if r["status"] in ("queued", "running"):
                try: self._call("POST", f"/api/runs/{r['id']}/stop", json={})
                except TwinError: pass                # it ended by itself in the meantime


def again(f, t, tries=4):
    """Runs f(); after a lost connection frees the twin and starts f again."""
    for k in range(tries):
        try: return f()
        except (requests.ConnectionError, requests.Timeout, TwinError, StopIteration) as e:
            print("   lost:", repr(e)[:150], "- starting this case again", flush=True)
            if k == tries - 1: raise
            time.sleep(20 * (k + 1)); t.free()


def connect():
    if Twin is object: raise SystemExit("afm_client.py is missing: download it from the twin's site after login and put it in this folder")
    key = os.environ.get("AFM_TWIN_KEY", "").strip()
    if not key: raise SystemExit("AFM_TWIN_KEY is not set: put the key of your account of the twin in this variable")
    t = Patient(os.environ.get("AFM_TWIN_URL") or "https://smartafm.com", key=key, timeout=120)
    try: t.settings()
    except TwinError as e: raise SystemExit(f"the twin refused the key in AFM_TWIN_KEY ({str(e)[:100]})" if str(e)[:3] in ("401", "403") else f"the twin answered with an error: {str(e)[:200]}")
    return t


def both(line, ch): d = line.data[ch]; k = list(d); return np.concatenate([d[k[0]], d[k[-1]]]) if len(k) > 1 else d[k[0]]


ALLOWED = ("Amplitude", "Phase", "Deflection", "Height", "ZSensor")      # the only channels that a controller may use in the organisers' test
MODEL_ONLY = ("Truth", "MaxForce", "MinForce", "NormMean")      # known to the model only: they may train and score a controller, not steer it


def hide(line):
    """The line as a controller gets it in the organisers' test: the allowed channels only, and without the numbers that the server itself computes for the line."""
    new = copy.copy(line); new.metrics = {}; new.data = {c: d for c, d in line.data.items() if c in ALLOWED}; return new


def way_in(run):
    """The way in of a force curve, allowed channels only: from the start to the smallest amplitude, where the tip turns back. Returns (way in, whole curve)."""
    c = {n: d for n, d in run.force_curve().items() if n in ALLOWED}; return np.arange(len(c["Amplitude"])) <= int(np.argmin(c["Amplitude"])), c


def look(line, free=90.):
    """Numbers of one line, in nm, nN and degrees. `free`: free-air phase; above it the tip is in the attractive regime. The forces, `pushing` and `true_err` need the
    model-only channels and are left out when a line does not have them."""
    if any(c not in line.data for c in MODEL_ONLY):
        h = {k.lower(): v for k, v in line.data["Height"].items()}; ph = both(line, "Phase"); return dict(ph_min=np.nanmin(ph), ph_med=np.nanmedian(ph), ph_max=np.nanmax(ph), attractive=np.nanmean(ph > free), amp_err=np.nanstd(both(line, "Amplitude")) * 1e9, trace_retrace=np.nanstd(h["trace"] - h.get("retrace", h["trace"])) * 1e9)
    d = {c: {k.lower(): v for k, v in q.items()} for c, q in line.data.items()}; h, t = d["Height"]["trace"], d["Truth"]["trace"]; r = d["Height"].get("retrace", h); ph = both(line, "Phase"); a = both(line, "Amplitude"); e = h - t; e = e - np.median(e)
    return dict(force=np.nanmax(both(line, "MaxForce")) * 1e9, f99=np.nanpercentile(both(line, "MaxForce"), 99) * 1e9, f50=np.nanmedian(both(line, "MaxForce")) * 1e9, fmin=np.nanmin(both(line, "MinForce")) * 1e9, ph_min=np.nanmin(ph), ph_med=np.nanmedian(ph), ph_max=np.nanmax(ph), attractive=np.nanmean(ph > free), pushing=np.nanmean(both(line, "NormMean") > 0), amp_err=np.nanstd(a) * 1e9, true_err=np.sqrt(np.nanmean(e ** 2)) * 1e9, trace_retrace=np.nanstd(h - r) * 1e9)


def show(d): return " ".join(f"{k} {v:.2f}" for k, v in d.items())

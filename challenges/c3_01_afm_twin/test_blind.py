"""Do all five tasks use only the channels allowed by the organisers (Amplitude, Phase, Deflection, Height, Z sensor)?   python test_blind.py      (no account needed)
A toy microscope, only good enough to make the programs run. First it sends lines and force curves in which any other channel raises an error when it is read. Then it sends the same data
with every other channel, and the server's own numbers, filled with absurd values: the decision must be the same. The older controllers that steer on the force fail, as they must."""
import json, tempfile, types
import numpy as np
import auto, control
from twin import ALLOWED, MODEL_ONLY


class Strict(dict):
    """A dictionary of channels that refuses everything outside the list."""
    read = set()
    def __getitem__(self, c):
        if c not in ALLOWED: raise KeyError(c)
        Strict.read.add(c); return super().__getitem__(c)


class Toy:
    """50 nm of amplitude per volt; repulsive (phase under 90) above 1.3 V; noise grows away from a gain of 30 and with the rate."""
    def __init__(self, k=3.43, spoil=False): self.k, self.spoil = k, spoil; self.s = dict(params=dict(k=k, Q=120., f0=60500.), scan=dict(drive_amp=.1, drive_freq=60500., scan_size=1e-6, points=128, lines=64, aspect="1:1")); self.rng = np.random.default_rng(0)
    def free(self): pass
    def settings(self): return dict(params=dict(self.s["params"]), scan=dict(self.s["scan"]))
    def set(self, scan=None, params=None, force=None, tune=None): self.s["scan"].update(scan or {}); self.s["params"].update(params or {})
    def tune(self, auto=False): self.s["scan"]["drive_amp"] = .1; return dict(q=120., f0=60500.)

    def force_curve(self, trig_ratio=.3, **_):
        A = self.s["scan"]["drive_amp"] * 10; r = np.r_[np.ones(100), np.linspace(1, trig_ratio, 300), np.linspace(trig_ratio, 1, 300)]; dip = np.where(r < .8, -20. if A >= 1.25 else 8., 0.) * (r < 1)
        c = Strict(Amplitude=r * A * 5e-8, Phase=90 + dip)
        if self.spoil: c = dict(c, **{n: np.full(700, 1e9) for n in ("Segment", "Force", "Indentation", *MODEL_ONLY)})
        return types.SimpleNamespace(wait=lambda poll: 0, force_curve=lambda: c)

    def image(self, hold, points, lines, scan_size, **scan):
        now, toy, count = dict(scan), self, [0]

        def line():
            g = now["gain"]; A = now["drive_amp"] * 10; r = toy.rng; x = np.arange(points); true = 1e-8 * (x // 16 % 2); bad = .05 + .2 * abs(np.log(g / 30)) + .05 * now["scan_rate"] * (30 / max(g, 1)) ** .5; h = lambda: true + r.normal(0, bad * 1e-9, points); count[0] += 1
            two = lambda f: dict(Trace=f(), Retrace=f()); d = dict(Height=two(h), Amplitude=two(lambda: now["setpoint_ac"] * 5e-8 * (1 + r.normal(0, bad / 100, points))), Phase=two(lambda: (70. if A > 1.3 else 115.) + r.normal(0, 1, points)))
            d = dict(d, **{c: two(lambda: np.full(points, 1e-3)) for c in (*MODEL_ONLY, "Other")}) if toy.spoil else Strict(d)
            return types.SimpleNamespace(data=d, number=count[0], line=count[0], metrics=dict(error_rms=1e-3) if toy.spoil else {})
        def lines_():
            while True: yield line()
        return types.SimpleNamespace(lines=lines_, next=lambda scan: now.update(scan), stop=lambda: 0)


def decided(k, task, spoil):
    with tempfile.TemporaryDirectory() as d: r = auto.main(["--task", str(task), "--lines", "6", "--out", d], Toy(k, spoil)); return r and r["settings"]


def radius_found(k, spoil):
    with tempfile.TemporaryDirectory() as d: auto.main(["--task", "5", "--out", d], Toy(k, spoil)); r = json.load(open(d + "/settings.json")); return r["radius_m"], r["from_image_m"], r["refused"]


if __name__ == "__main__":
    for k in (3.43, 26.):
        for task in (1, 2, 3, 4): a, b = decided(k, task, False), decided(k, task, True); assert a and a == b, (k, task, a, b); print(f"ok: task {task}, {k} N/m, same decision with and without the other channels\n")
        R = [radius_found(k, s) for s in (False, True)]; assert R[0] == R[1], R; print(f"ok: task 5, {k} N/m, same answer with and without the other channels\n")
    for f in (lambda p: control.gentle(p, 5.), lambda p: control.gentle_up(p, 5.), control.repulsive_plain):
        try: f(control.Probe(Toy(), blind=True))
        except KeyError as e: print("as expected, this older controller needs", e)
        else: raise AssertionError("a force-steered controller ran without the force")
    assert Strict.read <= set(ALLOWED); print(f"\nchannels read: {', '.join(sorted(Strict.read))}; all checks passed")

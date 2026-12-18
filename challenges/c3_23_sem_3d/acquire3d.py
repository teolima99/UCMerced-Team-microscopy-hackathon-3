"""Record a tilt series of one S3 task with the kit's microscope and save it.

    python acquire3d.py S3-a 3          option B, the harness
    python acquire3d.py S3-a 3 A        option A, the twin (started and stopped here; PORT=8523)

S3-b and S3-c, for stereo.py: 35 views, 6 directions around the specimen at 45 deg of tilt and one from above, each with 4 neighbours 8 deg away.
Wider steps do not work: the texture is relief, its shading changes with the view, and at 34 deg the same patch no longer looks the same (median
correlation 0.1-0.2, against 0.3-0.7 at 8 deg). Five quick frames of a wider field come first: they give the height on which the series is centred.
S3-a and S3-d, for rounds.py: 9 views far apart. A sphere is a circle from every side, so nothing has to look the same in two views.
The session starts up to about 10 um out of focus. `focus` finds the sharpest of a few quick frames (not used for S3-b, whose tolerance is wide).
The stage poses are the ones that were asked for. The true surface is not touched here; names with `truth_` are for checks on practice seeds only."""
import contextlib
import os
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
from kit import OUT
from mlm3.sem import grab, image_angle_deg, last_truth, open_session, set_kv
from mlm3.sem.score import S3_TASKS
from scipy.ndimage import gaussian_filter

STEREO = [(45 + t, (r + dr) % 360) for r in range(0, 360, 60) for t, dr in ((0, -11), (-8, 0), (0, 0), (8, 0), (0, 11))] \
    + [(8, 180), (8, 270), (0, 0), (8, 0), (8, 90)]             # straight from above: the only view to the bottom of narrow valleys
ROUND = [(0, 0)] + [(30, r) for r in (0, 90, 180, 270)] + [(50, r) for r in (45, 135, 225, 315)]
VIEWS = {"S3-a": ROUND, "S3-b": STEREO, "S3-c": STEREO, "S3-d": ROUND}
REFERENCES = list(range(2, 35, 5))
Z_MID = {"S3-a": 0.15, "S3-b": 3.0, "S3-c": 0.0, "S3-d": 0.35}     # um, typical height kept in the middle of the field


@contextlib.contextmanager
def twin_server(port):
    """The organisers' twin (option A) on its own port."""
    with socket.socket() as c:
        if c.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("port %d is in use: choose PORT" % port)
    log = tempfile.mktemp(suffix=".log")
    p = subprocess.Popen([sys.executable, "-m", "sem_twin", "--host", "127.0.0.1", "--api-port", str(port), "--page-port", str(port + 50), "--no-browser",
                          "--no-workbench"], cwd=os.path.join(os.environ["EDMORE"], "vendor/sem-twin"), stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            time.sleep(1)
            if "EM API: 127.0.0.1:%d" % port in open(log).read():
                break
        else:
            raise RuntimeError("the twin did not start, see " + log)
        yield
    finally:
        p.terminate()
        p.wait()


def neutral(twin):
    """Option A keeps stigmators, their centring and the beam current from one session to the next, while the hidden errors are drawn again. Without
    this, only the first sample after a start of the simulator is recorded as intended: the second one of S2-b lost a quarter of its focus, and
    S3-a after S2-b found no sphere. To be called after the aperture is set: the current is then the lowest that this aperture gives."""
    for n in ("AP_STIG_X", "AP_STIG_Y", "AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y"):
        twin.Set(n, 0.0)
    twin.Set("AP_IPROBE", 1e-10)


def focus(twin, tmp):
    """Correction of the working distance (m): the sharpest of a coarse and a fine sweep over the same field, with a parabola at the top. The coarse
    sweep goes on while the sharpest frame is the last one."""
    wd = twin.Get("AP_WD")[1]
    twin.Set("DP_IMAGE_STORE", "512 * 384")
    twin.Execute("CMD_SCANRATE4")

    def sharpness(d):
        twin.Set("AP_WD", wd + d)
        a = grab(twin, tmp).astype(float)
        return (gaussian_filter(a, 1.0) - gaussian_filter(a, 3.0)).var()
    best = 0.0
    for step, n in ((2.5e-6, 5), (0.8e-6, 3)):
        z = list(best + step * np.arange(-n, n + 1))
        q = [sharpness(d) for d in z]
        while np.argmax(q) in (0, len(q) - 1) and len(q) < 2 * n + 7:
            first = np.argmax(q) == 0
            d = z[0] - step if first else z[-1] + step
            z.insert(0 if first else len(z), d)
            q.insert(0 if first else len(q), sharpness(d))
        k = int(np.clip(np.argmax(q), 1, len(q) - 2))
        a, b, c = q[k - 1:k + 2]
        best = z[k] + 0.5 * step * np.clip((a - c) / (a - 2 * b + c), -1, 1)
    return best


def series(s, views, z_um, dz, tmp, each=None):
    """Frames at the (tilt, rotation) pairs of `views`, with the stage read-backs and the clock after each. each(i, images, stage): called after frame i."""
    img, stage, clocks = [], [], []
    for i, (t, r) in enumerate(views):
        s.goto_region(t, r, z_um=z_um, wd_correction_m=dz)
        img.append(grab(s.twin, tmp))
        _, x, y, z, tt, rr, _ = s.twin.GetStagePosition()
        stage.append((x * 1e3, y * 1e3, tt, rr))
        clocks.append(s.clock_s)
        if each:
            each(i, img, stage)
    return np.array(img), np.array(stage), clocks


def record(s, task, truth_name=None, probe=None, each=None):
    """The tilt series of an open session. truth_name: also save the true surface of a few views, for checks on practice seeds.
    probe(data): given five quick frames of a field twice as wide, returns the middle height (um) of the region, on which the series is then centred.
    each(i, data, middle height): called after every fifth frame, when a direction is complete, with its middle frame i: matching can work while the
    microscope records."""
    twin, roi = s.twin, S3_TASKS[task]["roi_um"]
    tmp = tempfile.mktemp(suffix=".tif")
    set_kv(twin, 5.0)
    twin.Set("DP_APERTURE", 2)                                  # 10 um: the depth of field has to hold a tilted field
    if s.backend != "harness":
        neutral(twin)
    twin.Set("AP_MAG", 1003.4e-3 / (1.6 * roi * 1e-6))
    z_um, extra = Z_MID[task], {}
    s.goto_region(0, 0, z_um=z_um)
    dz = focus(twin, tmp) if task != "S3-b" else 0.0

    def data(img, stage):
        return dict(task=task, seed=s.seed, images=np.array(img), stage=np.array(stage), pixel_um=twin.Get("AP_PIXEL_SIZE")[1] * 1e6,
                    angle_deg=image_angle_deg(twin), pivot_mm=s.pivot_mm(), roi_um=s.roi_um, backend=s.backend)
    if probe:
        twin.Set("AP_MAG", 1003.4e-3 / (3.2 * roi * 1e-6))
        twin.Set("DP_IMAGE_STORE", "512 * 384")
        twin.Execute("CMD_SCANRATE5")
        img, stage, clocks = series(s, VIEWS[task][:5], z_um, dz, tmp)
        extra = {"probe_" + k: v for k, v in data(img, stage).items() if k in ("images", "stage", "pixel_um")}
        new = probe(data(img, stage))
        dz += (new - z_um) * 1e-6                               # the surface in focus at tilt 0 stays where it was found
        print("clock %.0f s: middle height %.1f um, focus correction %.2f um" % (s.clock_s, new, dz * 1e6), flush=True)
        z_um = new
        twin.Set("AP_MAG", 1003.4e-3 / (1.6 * roi * 1e-6))
    twin.Set("DP_IMAGE_STORE", "1024 * 768")
    twin.Execute("CMD_SCANRATE%d" % int(os.environ.get("RATE", {"S3-a": 5, "S3-d": 4}.get(task, 6))))

    def after(i, img, stage):
        if i in (0, 2, 5, 17) and truth_name:
            L = last_truth(twin, ("world_nm",))["world_nm"] * 1e-3
            np.savez_compressed(OUT / f"{truth_name}_truth_view{i}.npz", world_um=L)
        if each and i % 5 == 4:
            each(i - 2, data(img, stage), z_um)
    img, stage, clocks = series(s, VIEWS[task], z_um, dz, tmp, after)
    print("%d frames, clock %.0f s, focus correction %.2f um" % (len(img), clocks[-1], dz * 1e6), flush=True)
    return {**data(img, stage), **extra, "clock_s": clocks[-1], "clocks": clocks, "z_um": z_um}


def run(task, seed, option="B"):
    s = open_session(task, seed, prefer="harness") if option == "B" else open_session(task, seed, port=int(os.environ.get("PORT", 8523)))
    if (s.backend == "harness") != (option == "B"):
        raise RuntimeError("wrong backend: " + s.backend)
    name = f"{task}_{seed}" + ("_A" if option == "A" else "")
    probe = None
    if task in ("S3-b", "S3-c"):
        from stereo import middle as probe                      # here, because stereo imports this file
    np.savez_compressed(OUT / f"{name}.npz", **record(s, task, None if os.environ.get("NO_TRUTH") else name, probe))


if __name__ == "__main__":
    task, seed, option = sys.argv[1], int(sys.argv[2]), (sys.argv[3:] or ["B"])[0]
    with twin_server(int(os.environ.get("PORT", 8523))) if option == "A" else contextlib.nullcontext():
        run(task, seed, option)

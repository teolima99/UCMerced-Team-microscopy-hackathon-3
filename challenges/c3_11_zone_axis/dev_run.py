"""Practice: one run with the twin's truth printed beside each step (the run itself never sees it), then the kit's score.
    TWIN_PORT=7611 python dev_run.py SPECIMEN SEED"""
import sys
import tempfile
import traceback

from dev_common import *
import solution as sol

sample, seed = sys.argv[1], int(sys.argv[2])
m, cfg, t0 = start(sample=sample, seed=seed, lod="auto")
sp = za.ms.build(sample)


def nearest():
    """The particle nearest the centre of the twin's last frame, and its distance (nm)."""
    x, y = truth(cfg)["centre_nm"]
    ps = sp.truth(x - 200, y - 200, x + 200, y + 200)["particles"]
    return min(((math.hypot(q["x_nm"] - x, q["y_nm"] - y), q) for q in ps), key=lambda v: v[0], default=(None, None))


def hook(tag, S=None, **kw):
    if tag in ("eucentric", "focus"):
        t = metrics(cfg)
        print("   TRUTH %s: height %.3f um, defocus %.0f nm (Scherzer %.0f), beam tilt %.2f mrad" % (
            tag, t["eucentricZ_um"], t["defocus_nm"], t["scherzer_nm"], t["rotationCentre_mrad"]), flush=True)
    if tag == "pattern":
        d, q = nearest()
        if q:
            a, b = (math.degrees(v) for v in (m.specimen.stage.position.a, m.specimen.stage.position.b))
            mis, uvw = za.zone_misorientation(np.array(q["orientation_matrix"]), za.ms.material(q["material"]).structure, a, b)
            print("   TRUTH pattern: %.0f nm from %s %s; nearest zone %s at %.2f mrad; the fit says %s at %.1f" % (
                d, q["material"], q["size_nm"], uvw, mis, kw["uvw"], kw["ang"]), flush=True)


t = time.time()
try:
    res = sol.run(m, sample, tempfile.mkdtemp(prefix="c311_"), hook=hook, verbose=True)
except Exception:
    traceback.print_exc()
    res = {}
print(json.dumps(za.score_sample(m, sample, res, time.time() - t), default=float))

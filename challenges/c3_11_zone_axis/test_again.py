"""The kit's own test for one specimen and seed, with the final program unchanged:
TWIN_PORT=7611 SOL=. python test_again.py SPECIMEN SEED OUTPUT_FOLDER > log/SPECIMEN_SEED.log
After the first image the kit's own score_sample() is called once more: the score if the run had ended there. The time this takes is taken off later."""
import functools, json, math, os, sys, time
from mlm3 import zone_axis as za
from tem_twin3 import multiscale as ms
sample, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
mod = za.load_solution(os.path.join(os.environ["SOL"], "solution.py"))
step, again, keep = mod.back_to_centre, mod.image_again, {}

def in_image(m):
    """Off-centre of the nearest crystal in the recorded image itself, as fraction of its field (the twin's own record of it)."""
    last = json.loads(m.service.autoscript.server.configuration.get_value("twin.mtruth")).get("last") or {}
    if last.get("kind") != "image":
        return dict(error="last frame is %s" % last.get("kind"))
    (cx, cy), f = last["centre_nm"], last["field_nm"]
    p = [q for q in ms.build(sample).truth(cx - f / 2, cy - f / 2, cx + f / 2, cy + f / 2).get("particles") or []
         if ms.material(q["material"]).kind == "crystal"]
    d = min((math.hypot(q["x_nm"] - cx, q["y_nm"] - cy), q["id"]) for q in p) if p else (None, None)
    return dict(off=d[0] / f if p else None, id=d[1], field_nm=f, lod=last.get("lod"))

def probe(S, sample, images):
    """After the first image: the score if the run ended here (without). Then centred (with: position of the second image,
    which starts at once). Then the second image; the kit scores the end of the run as always (again)."""
    t = time.time()
    keep["image1"] = in_image(S.m)
    keep["without"] = za.score_sample(S.m, sample, {"images": images}, t - keep["t0"])
    keep["probe_s"] = time.time() - t
    images = again(S, sample, images)
    keep["image2"] = in_image(S.m) if len(images) == 2 else None
    return images

def stepped(S):
    ok = step(S)
    keep["with_s"] = time.time() - keep["t0"] - keep["probe_s"]
    keep["with_focus"] = za.focus_factor(S.m)
    return ok
mod.back_to_centre, mod.image_again = stepped, probe

def run(*a, **k):
    keep["t0"] = time.time()
    return mod.run(*a, verbose=True, **k)
res = za.evaluate(run, seed, [sample], out, int(os.environ["TWIN_PORT"]))
r = res["runs"][0]
if "without" in keep:
    s = r["seconds"] - keep["probe_s"]
    r["score_raw"], r["score"] = r["score"], r["score"] * (1 + r["seconds"] / 1800) / (1 + s / 1800)
    r["seconds"] = s
else:
    keep["without"] = dict(r)          # no image: the step was never reached
print("RESULT", json.dumps(dict(seed=seed, sample=sample, again=r, **{k: v for k, v in keep.items() if k != "t0"}), default=float))

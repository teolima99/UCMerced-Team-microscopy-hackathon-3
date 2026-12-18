"""The simple rivals, run like solution.py by the organisers' evaluate.py, with their own (shorter) recording time.

S2: height from focus only, our best rule, no shape assumed. S3-a and d: the same program with the view from above only, every sphere on the ground.
S3-b and c: the matching of one direction (5 views), no vote between directions."""
import solution  # noqa: F401  (sets the paths)
import acquire
import acquire3d
import numpy as np
import rounds
import stereo
import surface
from mlm3.sem.score import S3_TASKS


def solve_s2(session):
    balls = session.task in ("S2-a", "S2-b")                   # the dense stack of the organisers' example: our 3 to 5 frames are too few for focus
    stack, wd, ground, wide, px = acquire.record(session, session.task, kit=balls)
    height, wd_px, image = surface.focus_only(stack, wd, ground, session.task, px, wide)
    return dict(image=image.astype(np.uint8), focus_wd_mm=wd_px * 1e3, height_um=height)


def solve_s3(session, out_path):
    task, n = session.task, 1 if session.task in rounds.SETUP else 5
    acquire3d.VIEWS[task] = acquire3d.VIEWS[task][:n]
    if n == 1:
        V = rounds.Views(acquire3d.record(session, task), only=0)
        rounds.write_mesh(out_path, *rounds.mesh(rounds.find(V, rounds.SETUP[task]), V.half, V.px * 4))
    else:
        d = acquire3d.record(session, task, probe=stereo.middle)
        q, X = stereo.match(d, 2, stereo.search_range(task, d["z_um"]))
        P = X[q > 0.5].cpu().numpy()
        stereo.write_ply(out_path, P[(np.abs(P[:, :2]) < 0.55 * S3_TASKS[task]["roi_um"]).all(1)])

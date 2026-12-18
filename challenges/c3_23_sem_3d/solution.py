"""The two functions the organisers call in their final evaluation. They only join the steps of this folder: record, reconstruct, write.

    python ext/MLM3_Challenges/sem_3d_surface/evaluate.py --solution challenges/c3_23_sem_3d/solution.py --task S3-a --seeds 201

The session is the guarded one of evaluate.py: no truth is read. S3-b and S3-c need a CUDA GPU (about 1 GB) to finish within the time limit."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MIC_ROOT", tempfile.mkdtemp())             # the programs keep their files there; nothing is needed from it
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import acquire  # noqa: E402
import acquire3d  # noqa: E402
import rounds  # noqa: E402
import stereo  # noqa: E402
import surface  # noqa: E402
from mlm3.sem.score import S3_TASKS  # noqa: E402


def solve_s2(session):
    """All-in-focus image, working distance (mm) and height (um) of every pixel of the last frame."""
    task = session.task
    stack, wd, ground, wide, px = acquire.record(session, task)
    height, wd_px, image = surface.ours(stack, wd, ground, task, px, wide)
    return dict(image=image.astype(np.uint8), focus_wd_mm=wd_px * 1e3, height_um=height)


def solve_s3(session, out_path):
    """The 3-D model as PLY: a mesh for S3-a and S3-d, a cloud of points for S3-b and S3-c."""
    task = session.task
    if task in rounds.SETUP:
        d = acquire3d.record(session, task)
        V = rounds.Views(d)
        S = rounds.find(V, rounds.SETUP[task])
        small = rounds.grains(V, S, d["images"].astype(float)) if task == "S3-d" else None
        rounds.write_mesh(out_path, *rounds.mesh(S, V.half, V.px * 4, small=small))
    else:
        P = stereo.model(session, task)[2]
        stereo.write_ply(out_path, P[(np.abs(P[:, :2]) < 0.55 * S3_TASKS[task]["roi_um"]).all(1)])

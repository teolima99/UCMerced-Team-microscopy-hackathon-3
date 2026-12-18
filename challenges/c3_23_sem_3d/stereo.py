"""3-D model from a tilt series: coarse-to-fine stereo with slanted planes, seven directions, and a vote between them.

    python stereo.py S3-b 3          # a GPU is needed in practice

At this magnification the beam is parallel, and the stage gives tilt and rotation: every view is a known affine projection
pixel = M p + c of the specimen point p (um, region frame). Nothing is fitted to the true surface.
Each direction is matched on images reduced 4 times, over a wide range of heights, and the result is refined at half and at full size."""
import math
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from acquire3d import REFERENCES, Z_MID, record
from geometry import cameras
from kit import OUT
from mlm3.sem.score import S3_TASKS
from scipy.ndimage import binary_dilation, binary_opening, find_objects, gaussian_filter, label

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SLOPES = [(0.0, 0.0)] + [(math.tan(math.radians(t)) * math.cos(a), math.tan(math.radians(t)) * math.sin(a))
                         for t, n in ((30, 6), (58, 10)) for a in np.arange(n) * 2 * math.pi / n]
SEARCH = {"S3-b": (-1.0, 25.0), "S3-c": (-20.0, 20.0)}            # um, heights tried on the first quick frames: wider than what they can show
HEIGHT_STEP = 3.5                                               # pixels of height: half a pixel of shift between views 8 deg apart


class Level:
    """The five views of one direction at one image size; view 0 is the middle one, whose pixels get a height."""

    def __init__(self, images, M, C, d):
        self.I, (self.n, self.H, self.W) = images, images.shape
        self.px = 1 / np.linalg.norm(M[0][0])                   # um
        inv = np.linalg.inv(np.vstack([M[0], d]))               # p = O + column * ec + row * er + h * d, h: height towards the gun (um)
        self.O, self.ec, self.er, self.d = (v.astype(float) for v in (-inv[:, :2] @ C[0], inv[:, 0], inv[:, 1], inv[:, 2]))
        self.K = [[(M[j] @ q).tolist() for q in (self.ec, self.er, self.d)] + [(M[j] @ self.O + C[j]).tolist()] for j in range(self.n)]
        self.cc, self.rr = torch.meshgrid(*(torch.arange(n, device=DEV, dtype=torch.float32) for n in (self.W, self.H)), indexing="xy")

    def points(self, h):
        return torch.stack([float(self.O[k]) + self.cc * float(self.ec[k]) + self.rr * float(self.er[k]) + h * float(self.d[k]) for k in range(3)], -1)

    def sample(self, j, h, c, r):
        """View j where it shows the points at height h above the pixels c, r of the middle view."""
        a, b, e, o = self.K[j]
        g = torch.stack([(2 * (o[0] + a[0] * c + b[0] * r + e[0] * h) + 1) / self.W - 1, (2 * (o[1] + a[1] * c + b[1] * r + e[1] * h) + 1) / self.H - 1], -1)
        return F.grid_sample(self.I[j][None, None], g[None], align_corners=False, padding_mode="zeros")[0, 0]

    @torch.no_grad()
    def sweep(self, z_range, r, batch=48):
        """Every pixel tries all heights of the range with 17 slopes; the correlation of a square window (half width r) decides."""
        def box(x):
            return F.avg_pool2d(x[:, None], 2 * r + 1, 1, r, count_include_pad=False)[:, 0]
        ref = self.I[0][None]
        mr = box(ref)
        vr = box(ref * ref) - mr ** 2
        z0 = self.points(0.0)[..., 2]
        lo, hi = (z_range[0] - z0) / float(self.d[2]), (z_range[1] - z0) / float(self.d[2])
        best = torch.full((self.H, self.W), -1.0, device=DEV)
        h, a, b = (torch.zeros_like(best) for _ in range(3))
        for sa, sb in SLOPES:                                   # change of h per um along columns and rows
            plane = (sa * (self.cc - self.W / 2) + sb * (self.rr - self.H / 2)) * self.px
            steps = torch.arange(float((lo - plane).min()), float((hi - plane).max()), HEIGHT_STEP * self.px, device=DEV)
            for k in range(0, len(steps), batch):
                H = plane + steps[k:k + batch, None, None]
                cc, rr, s = self.cc.repeat(len(H), 1), self.rr.repeat(len(H), 1), []
                for j in range(1, self.n):
                    w = self.sample(j, H.reshape(-1, self.W), cc, rr).reshape(H.shape)
                    mw = box(w)
                    s.append((box(ref * w) - mr * mw) / torch.sqrt((vr + 1e-4) * ((box(w * w) - mw ** 2).clamp(min=0) + 1e-4)))
                s = torch.stack(s).topk(3, 0).values.mean(0)    # the fourth view may be hidden
                v, i = torch.where((H > lo) & (H < hi), s, -1).max(0)
                m = v > best
                best, h = torch.where(m, v, best), torch.where(m, H.gather(0, i[None])[0], h)
                a, b = torch.where(m, sa, a), torch.where(m, sb, b)
        return [h, a, b]

    @torch.no_grad()
    def refine(self, P, r, spacing=1, rounds=1, first=0, use=None):
        """Each pixel tries its neighbours' planes and small random changes of its own, with its own slanted window. use: the pixels to work on."""
        o = torch.arange(-r, r + 1, spacing, device=DEV, dtype=torch.float32)
        oy, ox = [q.reshape(-1) for q in torch.meshgrid(o, o, indexing="ij")]
        idx = torch.arange(self.H * self.W, device=DEV) if use is None else use.reshape(-1).nonzero()[:, 0]
        n, parts = 6_000_000 // len(ox), []
        for k in idx.split(n):
            c, w = self.cc.reshape(-1)[k, None] + ox, self.rr.reshape(-1)[k, None] + oy
            R = self.sample(0, 0.0, c, w)
            R = R - R.mean(1, keepdim=True)
            parts.append((k, c, w, R, (R * R).mean(1) + 1e-4))

        def quality(q):
            out = torch.full((self.H * self.W,), -1.0, device=DEV)
            h, a, b = [x.reshape(-1) for x in q]
            for k, c, w, R, vr in parts:
                hw, s = h[k, None] + (a[k, None] * ox + b[k, None] * oy) * self.px, []
                for j in range(1, self.n):
                    S = self.sample(j, hw, c, w)
                    S = S - S.mean(1, keepdim=True)
                    s.append((R * S).mean(1) / torch.sqrt(vr * ((S * S).mean(1) + 1e-4)))
                out[k] = torch.stack(s).topk(3, 0).values.mean(0)
            return out.reshape(self.H, self.W)
        best, g = quality(P), torch.Generator(device=DEV).manual_seed(0)
        for n in range(first, first + rounds):
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (0, 5), (5, 0), (0, -5), (-5, 0)):
                q = [torch.roll(p, (dy, dx), (0, 1)) for p in P]
                q[0] = q[0] + (q[1] * dx + q[2] * dy) * self.px
                s = quality(q)
                m = s > best + 1e-4
                best, P = torch.where(m, s, best), [torch.where(m, u, v) for u, v in zip(q, P)]
            for k in range(6):
                f = 0.6 ** (n * 2 + k / 2)
                q = [p + w * f * torch.randn(best.shape, device=DEV, generator=g) for p, w in zip(P, (HEIGHT_STEP * self.px, 0.35, 0.35))]
                s = quality(q)
                m = s > best
                best, P = torch.where(m, s, best), [torch.where(m, u, v) for u, v in zip(q, P)]
        return best, P


def match(d, i, z_range, reduced=2):
    """Direction with middle view i: correlation and position (um) of every pixel. reduced: how many times the images are halved for the search."""
    px, views = float(d["pixel_um"]), [i] + [j for j in range(i - 2, i + 3) if j != i]
    im = np.log(gaussian_filter(d["images"][views].astype(float), (0, 1, 1)) + 10).astype(np.float32)
    M, C, D = cameras(d["stage"][views], d["pivot_mm"], d["roi_um"], float(d["angle_deg"]), px, im.shape[1:])
    im, half = torch.tensor(im, device=DEV), S3_TASKS[str(d["task"])]["roi_um"] / 2
    v = Level(F.avg_pool2d(im[None], 2 ** reduced)[0], M / 2 ** reduced, (C + 0.5) / 2 ** reduced - 0.5, D[0])
    best, P = v.refine(v.sweep(z_range, r=5), r=6, rounds=3)
    for k in range(reduced - 1, -1, -1):
        v = Level(F.avg_pool2d(im[None], 2 ** k)[0], M / 2 ** k, (C + 0.5) / 2 ** k - 0.5, D[0])
        P = [p.repeat_interleave(2, 0).repeat_interleave(2, 1) for p in P]
        side = torch.tensor([-0.5, 0.5], device=DEV)            # each pixel starts on the plane of the larger pixel it lies in
        P[0] = P[0] + (P[1] * side.repeat(v.W // 2) + P[2] * side.repeat(v.H // 2)[:, None]) * v.px
        use = (v.points(P[0])[..., :2].abs() < 1.15 * half).all(-1)
        best, P = v.refine(P, r=8, spacing=2, first=min(k, 1), use=use)
    X = v.points(P[0])
    return torch.where((X[..., 2] > z_range[0]) & (X[..., 2] < z_range[1]), best, -1), X


def middle(d):
    """Middle height (um) of the region, from five quick frames."""
    task = str(d["task"])
    q, X = match(d, 2, SEARCH[task], reduced=1)
    z = X[(q > 0.6) & (X[..., :2].abs() < S3_TASKS[task]["roi_um"] / 2).all(-1)][:, 2]
    if len(z) < 1000:
        print("the quick frames do not match: the usual height is kept", flush=True)
        return Z_MID[task]
    lo, hi = np.quantile(z.cpu().numpy(), (0.05, 0.95))
    return float(hi + (0 if task == "S3-b" else lo)) / 2         # the cubes lie on the stub, whose height is 0 by definition


def search_range(task, z):
    """Heights tried on the series (um). Fracture: 10 um to both sides of the middle; the frames of a 45 deg tilt show 8.5. Cubes: from the stub up."""
    return (-1.0, 20.0) if task == "S3-b" else (z - 10, z + 10)


def thinned(P, cell):
    """One point per cell, where at least two points fall: an even density over the surface, as a mesh would have, and no single strays."""
    P = P[torch.randperm(len(P), generator=torch.Generator().manual_seed(0)).to(DEV)]
    _, i, n = torch.unique(torch.floor(P / cell).long(), dim=0, return_inverse=True, return_counts=True)
    first = torch.full((len(n),), len(P), device=DEV).scatter_reduce(0, i, torch.arange(len(P), device=DEV), "amin")
    return P[first[n >= 2]]


def ground(d, ids, found, M, C, D, cell, tau):
    """S3-b: the bare stub between the cubes is smooth, so nothing can be matched there. It is flat and at height 0 by definition; here we find where
    it shows. Seen from above it is darker than the cubes' flat tops, the most frequent grey level. Its grey level in the tilted views is read at the
    places found so; a place is also taken if three directions show that level there and no surface above it."""
    half, shape = S3_TASKS["S3-b"]["roi_um"] / 2, d["images"].shape[1:]
    x = torch.arange(-1.1 * half, 1.1 * half, cell, device=DEV)
    G = torch.stack([*(v.reshape(-1) for v in torch.meshgrid(x, x, indexing="xy")), torch.zeros(len(x) ** 2, device=DEV)], -1)
    level, free = [], []
    for k, i in enumerate(ids):
        im = gaussian_filter(d["images"][i].astype(np.float32), 3)
        c, r = (G @ M[k].T + C[k]).round().long().unbind(1)
        inside = (c >= 0) & (r >= 0) & (c < shape[1]) & (r < shape[0])
        c, r = c.clamp(0, shape[1] - 1), r.clamp(0, shape[0] - 1)
        q, X = found[i]
        level.append(torch.tensor(im, device=DEV)[r, c])
        free.append(inside & ~((q[r, c] > 0.6) & ((X[r, c] - G) @ D[k] > 2.5 * tau)))
    n = np.convolve(np.bincount(im.astype(int).ravel(), minlength=256), np.ones(5), "same")     # the last direction is the one from above
    dark = (level[-1] < 0.92 * n[:200].argmax()) & free[-1]
    if dark.sum() < 100:
        return G[dark]
    same = [f & ((v / v[dark & f].median() - 1).abs() < 0.1) for v, f in zip(level, free) if (dark & f).any()]
    return G[dark | (torch.stack(same).sum(0) >= 3)]


def filled(P, half, cell, largest=4.0):
    """Planes over the holes that the model shows from above (smooth facets, where nothing can be matched), fitted to the rim of each hole; only
    if at least 30 % of the rim lies on the plane. largest: um2."""
    n = int(2.2 * half / cell)
    i = ((P[:, :2] + 1.1 * half) / cell).astype(int)
    ok = ((i >= 0) & (i < n)).all(1)
    top = np.full((n, n), -np.inf)
    np.maximum.at(top, (i[ok, 1], i[ok, 0]), P[ok, 2])
    empty, out = np.isinf(top), [P]
    holes, _ = label(binary_opening(empty))
    for k, s in enumerate(find_objects(holes), 1):
        s = tuple(slice(max(v.start - 3, 0), v.stop + 3) for v in s)
        hole = holes[s] == k
        rim = binary_dilation(hole, iterations=3) & ~empty[s]
        if hole.sum() * cell ** 2 > largest or rim.sum() < 10:
            continue
        r, c = np.nonzero(rim)
        A, z, w = np.column_stack([c, r, np.ones(len(r))]), top[s][rim], np.ones(len(r))
        for _ in range(20):                                     # least absolute deviations: the rim may hold a step
            p = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
            e = np.abs(z - A @ p)
            w = 1 / np.sqrt(np.maximum(e, 0.01))
        if (e < 2 * cell).mean() > 0.3:
            r, c = np.nonzero(binary_dilation(hole) & empty[s])
            out.append(np.column_stack([(c + s[1].start + 0.5) * cell - 1.1 * half, (r + s[0].start + 0.5) * cell - 1.1 * half, np.column_stack([c, r, np.ones(len(r))]) @ p]))
    return np.concatenate(out)


def fuse(d, found):
    """All directions together. found: {middle view: (correlation, positions)}. Every other direction that sees the place of a point votes: for it, if
    it finds the surface there too; against it, if it finds the surface behind it (it looks through the point). Points with more votes against go."""
    ids, task = sorted(found), str(d["task"])
    tau, shape = S3_TASKS[task]["tau_nm"] * 1e-3, d["images"].shape[1:]
    M, C, D = [torch.tensor(v, dtype=torch.float32, device=DEV) for v in cameras(d["stage"][ids], d["pivot_mm"], d["roi_um"], float(d["angle_deg"]), float(d["pixel_um"]), shape)]
    out = []
    for a, i in enumerate(ids):
        q, X = found[i]
        X, q = X[q > 0.3], q[q > 0.3]
        yes, no = (torch.zeros(len(X), dtype=torch.int32, device=DEV) for _ in range(2))
        for b, j in enumerate(ids):
            if a != b:
                c, r = (X @ M[b].T + C[b]).round().long().unbind(1)
                inside = (c >= 0) & (r >= 0) & (c < shape[1]) & (r < shape[0])
                c, r = c.clamp(0, shape[1] - 1), r.clamp(0, shape[0] - 1)
                above = (X - found[j][1][r, c]) @ D[b]
                sure = inside & (found[j][0][r, c] > 0.6)
                yes, no = yes + (sure & (above.abs() < tau)), no + (sure & (above > 2.5 * tau))
        out.append(X[(no <= yes) & ((yes > 0) | (q > 0.5))])
    P = thinned(torch.cat(out), tau / 2)
    if task == "S3-b":
        P = torch.cat([P, ground(d, ids, found, M, C, D, tau / 2, tau)])
    return filled(P.cpu().numpy(), S3_TASKS[task]["roi_um"] / 2, tau / 2)


def model(session, task, truth_name=None):
    """Records and matches at the same time. Returns the data, the result of every direction and the points of the model."""
    jobs, found, failed, spent = queue.Queue(), {}, [], []

    def work():
        while (job := jobs.get()) is not None:
            i, d, z, ready = job
            try:
                t0 = time.time()
                found[i] = match(d, i, search_range(task, z))
                found[i][0].sum().item()                        # wait for the graphics card
                spent.append((ready, time.time() - t0))
            except Exception as ex:                             # raised below, in the main thread
                failed.append(ex)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    try:
        d = record(session, task, truth_name, probe=middle, each=lambda *job: jobs.put((*job, session.clock_s)))
    finally:
        jobs.put(None)
        t.join()
    if failed:
        raise failed[0]
    joined, P = session.clock_s, fuse(d, found)
    # The simulator draws a frame for longer than its scan time. The clock does not count that, but the matching goes on. Without this gift:
    end = 0.0
    for ready, seconds in spent:
        end = max(end, ready) + seconds
    print("matching %s s; clock %.1f s; %.1f s if it had run only while the microscope really works" % (
        [round(v[1], 1) for v in spent], session.clock_s, session.clock_s + max(end - max(joined, d["clock_s"]), 0)), flush=True)
    return d, found, P


def write_ply(path, P):
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\ncomment um\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n" % len(P)).encode())
        f.write(P.astype("<f4").tobytes())


if __name__ == "__main__":
    task, name = sys.argv[1], "_".join(sys.argv[1:3])            # seed: 101, or 101_A for option A
    d, t0, found = dict(np.load(OUT / f"{name}.npz")), time.time(), {}
    for i in REFERENCES:
        found[i] = match(d, i, search_range(task, float(d["z_um"])))
        print(i, "%.0f s, median correlation %.2f" % (time.time() - t0, found[i][0].median()), flush=True)
    np.savez(OUT / f"{name}_maps.npz", q=np.array([found[i][0].cpu() for i in REFERENCES]), X=np.array([found[i][1].cpu() for i in REFERENCES]))
    write_ply(OUT / f"{name}_model.ply", fuse(d, found))

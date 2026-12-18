"""Height map of silk paper from a focus stack: depth from focus, pooled over each visible piece of fibre.

A pixel alone says little: the depth of field is 14-36 um and the frames are noisy. But the pieces of fibre between two bright outlines
are continuous, so the focus evidence of a whole piece is added up and one smooth surface is fitted to it."""
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter, label, maximum_filter, minimum_filter
from skimage.segmentation import watershed


def evidence(stack, focus, s_pool):
    """Fine-detail energy per frame without the noise part: the product of neighbouring frames, whose noise is independent.
    Returned on the mid heights between frames, pooled with a Gaussian of `s_pool` pixels."""
    b = [gaussian_filter(f, 0.7) - gaussian_filter(f, 2.0) for f in stack.astype(np.float32)]
    e = np.array([gaussian_filter(b[k] * b[k + 1], s_pool) for k in range(len(b) - 1)])
    return e, 0.5 * (focus[1:] + focus[:-1])


def peak(e, z, width):
    """Height where a bell of the expected width, plus a constant, fits the energy curve best (all pixels at once)."""
    hs = np.arange(z.min(), z.max() + 0.1, 1.0)
    G = np.exp(-0.5 * ((hs[:, None] - z[None]) / width) ** 2)
    G = G - G.mean(1, keepdims=True)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    shape = e.shape[1:]
    c = G @ e.reshape(len(z), -1)
    k = np.clip(c.argmax(0), 1, len(hs) - 2)
    i = np.arange(c.shape[1])
    a, o, p = c[k - 1, i], c[k, i], c[k + 1, i]
    h = hs[k] + np.clip(0.5 * (a - p) / (a - 2 * o + p - 1e-12), -1, 1)
    return h.reshape(shape), np.maximum(o, 0).reshape(shape)


def pieces(stack, px):
    """Regions between bright outlines, from the mean of the stack (low noise)."""
    m = gaussian_filter(stack.astype(np.float32).mean(0), 1.2)
    wide = gaussian_filter(m, 12)
    rim = m - wide
    seeds, _ = label(distance_transform_edt(rim < 0.35 * np.percentile(rim, 97)) > 3)
    return watershed(m, seeds)


SLOPE = 0.2                                                   # um of height per um along the fibre
FLOOR_GREY = 89                                                # seen through the pores: the flat stub, darker (82-87) than any fibre (92 and more)
FLOOR_RANGE = (-16, 0)                                         # um around the nominal stub height; both measured on practice seeds 3 and 4
MIN_PIXELS = 3000
INSET = 18                                                    # pixels between the outline and the pixels that are used
WIDTH = {True: 14.0, False: 7.0}                              # um, width of the focus curve: 98 nm pixels, 24 nm pixels


def fibre_height(stack, focus, px, pooled=True):
    width = WIDTH[px > 0.05]
    e, z = evidence(stack, focus, 3.0)
    if not pooled:
        e = np.array([gaussian_filter(a, 8) for a in e])
        return peak(e, z, width)[0].astype(np.float32)
    lab = pieces(stack, px)
    border = (maximum_filter(lab, 3) != minimum_filter(lab, 3))
    inner = distance_transform_edt(~border)
    out = np.zeros(lab.shape, np.float32)
    yy, xx = np.mgrid[:lab.shape[0], :lab.shape[1]].astype(np.float32)
    grey = stack.astype(np.float32).mean(0)
    floor = lab.max() + 1                                      # all pore floors are one surface: they are fitted together, level
    for i, o in enumerate(find_objects(lab), 1):
        q = (lab[o] == i) & (inner[o] > 12)
        if q.sum() >= 100 and np.percentile(grey[o][q], 30) < FLOOR_GREY:
            lab[o][lab[o] == i] = floor
    for i, o in enumerate(find_objects(lab), 1):
        hs = np.arange(*FLOOR_RANGE, 0.5) if i == floor else np.arange(z.min(), z.max(), 0.5)
        if o is None:
            continue
        m = lab[o] == i
        # the outline may belong to the fibre above: keep away from it
        for inset in (INSET, INSET / 2, 0):                    # small pieces have little interior: go closer to the outline
            use = m & (inner[o] >= inset)
            if use.sum() >= MIN_PIXELS:
                break
        E, X, Y = e[(slice(None),) + o][:, use], xx[o][use], yy[o][use]
        X0, Y0 = X.mean(), Y.mean()
        X, Y = X - X0, Y - Y0
        Em = E - E.mean(0)
        if i != floor:                                         # every pixel has one vote: the bright halo of a fibre above does not win
            size = np.linalg.norm(Em, axis=0)
            Em = Em / (size + np.median(size))
        s1 = Em.sum(1)
        G = np.exp(-0.5 * ((hs[:, None] - z[None]) / width) ** 2)
        G -= G.mean(1, keepdims=True)
        G /= np.linalg.norm(G, axis=1, keepdims=True)
        h0 = hs[np.argmax(G @ s1)]
        p = np.array([h0, 0.0, 0.0])
        L = max(X.std(), 1), max(Y.std(), 1)
        if use.sum() > 400 and i != floor:                                      # a tilted plane, by coordinate search on the summed evidence
            st = max(1, use.sum() // 20000)
            Es, Xs, Ys = Em[:, ::st], X[::st] / L[0], Y[::st] / L[1]

            def f(p):
                g = np.exp(-0.5 * ((z[:, None] - (p[0] + p[1] * Xs + p[2] * Ys)[None]) / width) ** 2)
                g -= g.mean(0)
                tilt = np.hypot(p[1] / L[0], p[2] / L[1]) / px     # fibres lie nearly flat: a slope of 0.2 costs 14 % of the evidence
                return np.sum(Es * g) / np.sqrt(np.sum(g * g)) * np.exp(-0.5 * (tilt / SLOPE) ** 2)
            best = f(p)
            for step in (6.0, 3.0, 1.5, 0.7, 0.3):
                for _ in range(8):
                    moved = False
                    for k in range(3):
                        for s in (-step, step):
                            q = p.copy()
                            q[k] += s
                            v = f(q)
                            if v > best:
                                best, p, moved = v, q, True
                    if not moved:
                        break
        out[o][m] = np.clip(p[0] + p[1] * (xx[o][m] - X0) / L[0] + p[2] * (yy[o][m] - Y0) / L[1], focus.min(), focus.max())
    return out

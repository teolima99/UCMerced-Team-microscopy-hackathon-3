"""Small objects that one threshold for the whole map misses. A small disc reads softer than a large one, because the tip also feels the soft matrix under and around it, so it must be compared with the matrix NEXT to it:
local slope = slope (smoothed over 1 pixel) - median of the matrix in a window of 41 x 41 pixels.
  flat areas  connected stiff pieces (global threshold of regions.py) over 3 % of the map
  discs       round spots whose top stands at least CUT above the local matrix, or at least WEAK if the height map has a bump there too (BUMP times the spread of the matrix); each is outlined at half of its own height, so a soft small disc is not cut short and a stiff large one does not swell
  fibres      what is left above the local matrix and is long or branched, not round; not close to a disc or a flat area, where the tip touches the side of the object
  matrix      the rest
All limits were set on two PS-LDPE maps (1 and 2) and then kept: ../c1_13_force_segmentation/count_discs.py compares the result with discs counted by eye in other maps."""
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
from regions import fill, mad

CUT, WEAK, NOISE, BUMP, WINDOW, FLAT, SADDLE = 0.10, 0.04, 5.0, 4.0, 41, 0.03, 0.75          # slope units (twice); times the spread of the matrix (slope, height); pixels; share of the map; two tops are one disc if the saddle between them is above this share of the lower one
ROUND = dict(elongation=2.0, solidity=0.85, radius=1.2); FIBRE, MIN_FIBRE = 0.02, 20          # slope units; pixels
SMOOTH, DIST = 0.5, 2          # pixels: smoothing before the search for tops, smallest distance between two tops
NAMES = ('matrix', 'flat stiff areas', 'discs', 'fibres')


def local_level(v, skip):
    """median of v in a window around each pixel, without the pixels in skip (on every 4th pixel, then interpolated)"""
    u = np.where(skip, np.nan, v); H, W = v.shape; r = WINDOW // 2; g = np.full((H // 4 + 1, W // 4 + 1), np.nan)
    for a in range(g.shape[0]):
        for b in range(g.shape[1]):
            y, x = min(4 * a, H - 1), min(4 * b, W - 1); q = u[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]; q = q[np.isfinite(q)]
            if q.size > 60: g[a, b] = np.median(q)
    if not np.isfinite(g).any(): return np.full(v.shape, np.nanmedian(v))
    g = g[tuple(ndi.distance_transform_edt(~np.isfinite(g), return_distances=False, return_indices=True))]; return ndi.map_coordinates(g, np.mgrid[0:H, 0:W] / 4, order=1, mode='nearest')


def _merge(ws, v):
    """joins the pieces of one disc: neighbours whose saddle is nearly as high as the lower of the two tops"""
    top = np.r_[0, ndi.maximum(v, ws, np.arange(1, ws.max() + 1))] if ws.max() else np.zeros(1); par = np.arange(len(top)); sad = {}
    def root(i):
        while par[i] != i: i = par[i]
        return i
    for s1, s2 in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))), ((slice(None, -1), slice(None)), (slice(1, None), slice(None))), ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))), ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)))):
        A, B = ws[s1], ws[s2]; k = (A != B) & (A > 0) & (B > 0)
        for a, b, c in zip(A[k], B[k], np.minimum(v[s1], v[s2])[k]): q = (min(a, b), max(a, b)); sad[q] = max(sad.get(q, -9), c)
    for (a, b), c in sad.items():
        if c > SADDLE * min(top[a], top[b]): par[root(a)] = root(b)
    return np.array([root(i) for i in range(len(par))])[ws]


def find(slope, threshold, height=None):
    """slope map, global threshold and, if there is one, height map (any unit) -> dict(kind = map of 0-3 in the order of NAMES, label = number of the disc or 0, discs = list of dict(y, x, radius in pixels, contrast = height of its top above the local matrix, slope = median inside), contrast_cut)"""
    s = fill(slope).astype(float); g1 = ndi.gaussian_filter(s, 1.0); stiff = ndi.median_filter(s, 3) > threshold; l = label(stiff); area = np.bincount(l.ravel()); area[0] = 0; flat = area[l] > FLAT * s.size
    near = ndi.binary_dilation(flat, iterations=4); large = np.zeros(s.shape, int); n = 0; rows = []
    for p in regionprops(label(ndi.binary_fill_holes(stiff & ~flat))):          # large discs: the global threshold is right for them
        if p.area > 250: n += 1; large[tuple(p.coords.T)] = n; rows.append(dict(y=p.centroid[0], x=p.centroid[1], radius=float(np.sqrt(p.area / np.pi))))
    skip = near | ndi.binary_dilation(large > 0, iterations=3); rest = g1 - local_level(g1, near | stiff); cut = max(NOISE * mad(rest[~skip]), CUT) if (~skip).any() else CUT; lab = large.copy()
    weak = max(NOISE * mad(rest[~skip]), WEAK) if height is not None and (~skip).any() else cut; weak = min(weak, cut); bump = None
    if height is not None: h = fill(height).astype(float); h = ndi.gaussian_filter(h - np.median(h, 1, keepdims=True), 1.0); bump = h - local_level(h, near | stiff); bump /= mad(bump[~skip])
    v = ndi.gaussian_filter(rest, SMOOTH)
    pk = peak_local_max(np.where(skip, 0, v), min_distance=DIST, threshold_abs=weak, exclude_border=False); mk = np.zeros(s.shape, int); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1); ws = _merge(watershed(-v, mk, mask=(rest > weak / 2) & ~skip), v)
    for p in regionprops(ws):
        m = p.image; q = p.slice; top = np.percentile(rest[q][m], 98); m = label(m & (rest[q] > .5 * top))
        if not m.max(): continue
        m = ndi.binary_fill_holes(m == np.argmax(np.bincount(m.ravel())[1:]) + 1); o = regionprops(m.astype(int))[0]; r = float(np.sqrt(o.area / np.pi)); y, x = o.centroid[0] + q[0].start, o.centroid[1] + q[1].start
        edge = q[0].start == 0 or q[1].start == 0 or q[0].stop == s.shape[0] or q[1].stop == s.shape[1]          # cut by the border of the map: may look long
        if top < cut and not bump[max(0, int(y) - 2):int(y) + 3, max(0, int(x) - 2):int(x) + 3].max() > BUMP: continue
        if r >= ROUND['radius'] and o.major_axis_length <= ROUND['elongation'] * (2 if edge else 1) * max(o.minor_axis_length, 1) and o.solidity > ROUND['solidity']: n += 1; lab[q][m] = n; rows.append(dict(y=y, x=x, radius=r))
    for i, d in enumerate(rows): m = lab == i + 1; d.update(contrast=float(np.percentile(rest[m], 98)), slope=float(np.median(s[m])))
    far = np.full(s.shape, np.inf)          # distance from the discs, less the width of their side (it grows with the disc)
    if rows: e, (a, b) = ndi.distance_transform_edt(lab == 0, return_indices=True); far = e - 6 - .6 * np.array([0.] + [d['radius'] for d in rows])[lab[a, b]]
    free = (far > 0) & ~near & ~stiff; fib = np.zeros(s.shape, bool); fcut = max(FIBRE, NOISE * .28 * mad((s - g1)[free])) if free.any() else FIBRE          # 0.28 = what is left of pixel noise after the smoothing
    for _ in range(3):          # the level is taken again without the fibres found so far: in a dense net they would lift it
        loc = g1 - local_level(g1, near | stiff | (lab > 0) | fib); new = np.zeros(s.shape, bool)
        for p in regionprops(label((loc > fcut) & free)):
            if p.area >= MIN_FIBRE and (p.major_axis_length > ROUND['elongation'] * max(p.minor_axis_length, 1) or p.solidity < ROUND['solidity']): new[tuple(p.coords.T)] = True
        fib = new
    kind = np.zeros(s.shape, np.uint8); kind[fib] = 3; kind[flat] = 1; kind[lab > 0] = 2
    return dict(kind=kind, label=lab, discs=rows, contrast_cut=float(cut), fibre_cut=float(fcut), local=rest)

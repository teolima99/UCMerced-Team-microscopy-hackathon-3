"""Orientation of one small crystal from a few nano-beam diffraction patterns taken at known stage tilts, for any crystal.

    cr = crystal("Au")
    p = Spots(pattern, mrad_per_px, lam_nm, (alpha, beta))     # alpha, beta: stage tilt in degrees
    fit = find_orientation(cr, [p, ...], t_range=(4, 14))      # fit["R"]: crystal Cartesian -> specimen frame
    a, b, uvw, angle = nearest_zone(cr, fit["R"], (alpha, beta))

Model: every reflection G lies at G_xy * lambda and has the two-beam intensity sin^2(pi t s') / (xi s')^2, s'^2 = s^2 +
1/xi^2, excitation error s = -(G_z + lambda g^2 / 2). Coarse step: all beam directions of the crystal (the part that its
symmetry leaves), each compared with the pattern at all in-plane angles by a correlation in polar coordinates (as
py4DSTEM does, Ophus et al. 2022). Fine step: the best ones are refined with the model on all patterns together."""
import itertools
import math

import numpy as np
from scipy import ndimage as ndi

from scattering import f_e
from zone import pattern_geometry, spot_map, _sample

G_MAX = 12.0                # 1/nm: reflections used
FLOOR = 1e-2                # intensities below this fraction of the brightest spot are not told apart
SPRING = 1.0                # holds the tilts in the fit of spot positions after the coarse search, (1/nm)^2
WEAK = 4e-4                 # nor those below this fraction of the transmitted beam
NEAR = 3.0                  # radii of the central disc around the beam that are left out
B_FALL = (0.0, 0.01, 0.02)  # nm^2: free fall-off of the intensities with g


def _hex(a, c):
    return np.array([[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]])


def _fcc(a, *atoms):
    f = ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))
    return np.eye(3) * a, [(el, np.add(o, v)) for el, o in atoms for v in f]


def _hematite(a=0.5036, c=1.3749, zf=0.3553, xo=0.3059):           # R-3c, hexagonal cell: Fe 12c, O 18e
    r = ((0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3))
    fe = [(0, 0, zf), (0, 0, .5 - zf), (0, 0, -zf), (0, 0, .5 + zf)]
    o = [(xo, 0, .25), (0, xo, .25), (-xo, -xo, .25), (-xo, 0, .75), (0, -xo, .75), (xo, xo, .75)]
    return _hex(a, c), [("Fe", np.add(p, v)) for p in fe for v in r] + [("O", np.add(p, v)) for p in o for v in r]


# textbook lattice constants (nm); third entry: rotations of the crystal that leave a pattern unchanged (Laue class)
CRYSTALS = {
    "MgO": (*_fcc(0.4212, ("Mg", (0, 0, 0)), ("O", (.5, .5, .5))), "cubic"),
    "Au": (*_fcc(0.4078, ("Au", (0, 0, 0))), "cubic"),
    "Ag": (*_fcc(0.4085, ("Ag", (0, 0, 0))), "cubic"),
    "FeO": (*_fcc(0.4307, ("Fe", (0, 0, 0)), ("O", (.5, .5, .5))), "cubic"),
    "Fe2O3": (*_hematite(), "trigonal"),
    "ZnO": (_hex(0.3250, 0.5207), [("Zn", (1 / 3, 2 / 3, 0)), ("Zn", (2 / 3, 1 / 3, .5)), ("O", (1 / 3, 2 / 3, .382)),
                                   ("O", (2 / 3, 1 / 3, .882))], "hexagonal"),
}


def rot(axis, ang):
    """Rotation matrix about a coordinate axis (0, 1, 2) by ang (rad)."""
    c, s = math.cos(ang), math.sin(ang)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    R = np.eye(3)
    R[i, i] = R[j, j] = c
    R[i, j], R[j, i] = -s, s
    return R


def small_rot(v):
    """Rotation matrix of a rotation vector (rad)."""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def stage(ab_deg):
    """Specimen -> beam frame (x right, y up, z along the beam) of the double-tilt stage: alpha about x, beta about y."""
    return rot(1, math.radians(ab_deg[1])) @ rot(0, math.radians(ab_deg[0]))


class Crystal:
    def __init__(self, name, lam_nm, shell=None):
        """shell: crystal of a shell whose axes are parallel to those of the core (a constant of the specimen)."""
        self.name, self.lam = name, lam_nm
        A, atoms, laue = CRYSTALS[name]
        self.A = np.asarray(A, float)
        B = np.linalg.inv(self.A).T                                    # reciprocal vectors (rows), 1/nm
        n = [int(G_MAX * np.linalg.norm(v)) + 1 for v in self.A]
        hkl = np.array([h for h in itertools.product(*[range(-k, k + 1) for k in n]) if any(h)], float)
        G = hkl @ B
        g = np.linalg.norm(G, axis=1)
        k = g <= G_MAX
        hkl, G, g = hkl[k], G[k], g[k]
        F = sum(f_e(el, g / 10) * np.exp(2j * math.pi * hkl @ np.asarray(x, float)) for el, x in atoms)
        F = np.abs(F) * 0.1 * np.exp(-0.004 * g ** 2 / 4)                 # nm
        k = F > 0.01 * F.max()
        self.hkl, self.G, self.g, F = hkl[k], G[k], g[k], F[k]
        e = 1.22643 / lam_nm                                           # gamma from the wavelength
        volts = (-1 + math.sqrt(1 + 4 * 0.97845e-6 * e ** 2)) / (2 * 0.97845e-6)
        self.w = ((1 + volts / 510998.95) * lam_nm * F / (math.pi * abs(np.linalg.det(self.A)))) ** 2     # 1/xi^2
        self.laue = laue
        self.column, self.area, self.core = np.ones(len(g[k])), np.ones(len(g[k])), slice(0, len(g[k]))
        self.w_root = np.sqrt(self.w)
        self.zones = np.array([v for v in itertools.product(range(-3, 4), repeat=3)
                               if any(v) and math.gcd(*[abs(i) for i in v]) == 1])
        z = self.zones @ self.A
        self.zdir = z / np.linalg.norm(z, axis=1, keepdims=True)
        self.clear = np.array([self._two_rows(d) for d in self.zdir])
        self.clear = self.clear > 0.1 * self.clear.max()                  # zones that can be recognised
        self._lib = None
        if shell:                                                        # column (over the outer width) and area of core and shell
            c = Crystal(shell, lam_nm)
            n = len(self.g)
            self.core = slice(0, n)
            self.G, self.g, self.w = np.concatenate([self.G, c.G]), np.concatenate([self.g, c.g]), np.concatenate([self.w, c.w])
            self.column = np.where(np.arange(len(self.g)) < n, CORE, 1.0)
            self.area = np.where(np.arange(len(self.g)) < n, CORE ** 2, 1.0)
            both = [Q for Q in self.symmetry() if any(np.allclose(Q, q) for q in c.symmetry())]
            self.variants = [np.eye(3)]                                   # one core pattern, different places of the shell
            for Q in self.symmetry():
                if not any(np.allclose(Q @ V.T, q) for V in self.variants for q in both):
                    self.variants.append(Q)
            self._both = both
            self.shell, self.shell_variants = c, [np.eye(3)]                  # the same from the side of the shell
            for Q in c.symmetry():
                if not any(np.allclose(Q @ V.T, q) for V in self.shell_variants for q in both):
                    self.shell_variants.append(Q)
        else:
            self.variants, self._both, self.shell = [np.eye(3)], self.symmetry(), None

    def _two_rows(self, d):
        """How well a pattern down the direction d fixes both tilts: zero if its zero layer is a single row of spots."""
        k = np.abs(self.G @ d) < 1e-6
        if k.sum() < 4:
            return 0.0
        q = self.G[k] @ np.linalg.svd(d[None])[2][1:].T * self.w_root[k, None]
        return float(np.linalg.eigvalsh(q.T @ q)[0])

    def symmetry(self):
        if self.laue == "cubic":
            return [np.array([[s[i] if p[i] == j else 0 for j in range(3)] for i in range(3)], float)
                    for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)
                    if np.linalg.det([[s[i] if p[i] == j else 0 for j in range(3)] for i in range(3)]) > 0]
        n = 6 if self.laue == "hexagonal" else 3
        two = rot(0, math.pi)                                           # a two-fold axis along a
        return [rot(2, 2 * math.pi * k / n) @ m for k in range(n) for m in (np.eye(3), two)]

    # ------------------------------------------------------------------ library of beam directions
    NR, NP, KEEP = 35, 360, 90

    def library(self, step_deg=0.8, width=0.05):
        """Polar maps (Fourier coefficients in the angle) of the spots for every distinct beam direction."""
        if self._lib is None:
            n = int(4 * math.pi / math.radians(step_deg) ** 2)
            i = np.arange(n) + 0.5                                        # evenly spread directions on the sphere
            th, ph = np.arccos(1 - 2 * i / n), math.pi * (1 + 5 ** 0.5) * i
            d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
            ref = np.array([0.62, 0.27, 0.74]) / np.linalg.norm([0.62, 0.27, 0.74])
            own = d @ ref
            for Q in self.symmetry():                                  # one of each set of equivalent directions
                d, own = d[own >= d @ Q.T @ ref - 1e-9], own[own >= d @ Q.T @ ref - 1e-9]
            Rs, F = [], np.zeros((len(d), self.NR, self.KEEP), np.complex64)
            for q, v in enumerate(d):
                x = np.cross([0, 1, 0] if abs(v[1]) < 0.9 else [1, 0, 0], v)
                x /= np.linalg.norm(x)
                R = np.stack([x, np.cross(v, x), v])
                Rs.append(R)
                b = self.G[self.core] @ R.T
                s = b[:, 2] + 0.5 * self.lam * self.g[self.core] ** 2
                k = np.abs(s) < 2.0
                amp = (self.w[self.core][k] / (s[k] ** 2 + width ** 2)) ** 0.25
                m = np.zeros((self.NR, self.NP))
                r, p = np.hypot(b[k, 0], b[k, 1]) / G_MAX * (self.NR - 2), (np.arctan2(b[k, 1], b[k, 0]) / (2 * math.pi) * self.NP) % self.NP
                for dr in (0, 1):
                    for dp in (0, 1):
                        np.add.at(m, (r.astype(int) + dr, (p.astype(int) + dp) % self.NP),
                                  amp * np.abs(1 - dr - r % 1) * np.abs(1 - dp - p % 1))
                m[0] = 0
                F[q] = np.fft.rfft(m, axis=1)[:, :self.KEEP] / (np.linalg.norm(m) + 1e-9)
            self._lib = np.array(Rs), np.conj(F)
        return self._lib


class Spots:
    """One pattern, prepared: background off, spots summed over a disc, the clear peaks listed. ab_deg: stage tilt; cover: part
    of the beam that falls on the particle; direct: (centre, radius) in pixels of the transmitted disc, from a pattern
    without a crystal (on a thick crystal near an axis a diffracted disc can be brighter)."""

    def __init__(self, P, mrad_per_px, lam_nm, ab_deg, cover=1.0, direct=None):
        P = np.asarray(P, float)
        self.centre, self.r_disc = direct or pattern_geometry(P)
        self.S, _, rr = spot_map(P, self.centre, self.r_disc)
        ring = np.minimum(rr / 6.0, 200).astype(int)                        # noise of a spot sum by distance from the beam
        v = ndi.median(np.abs(self.S), ring, np.arange(ring.max() + 1))
        self.noise = np.maximum(1.4826 * ndi.median_filter(v, 5), 1e-9)[ring]
        self.S[rr < NEAR * self.r_disc] = 0
        self.scale = lam_nm * 1e3 / mrad_per_px                          # px per 1/nm
        self.half = P.shape[0] / 2 - self.r_disc - 2
        self.ab = tuple(float(v) for v in ab_deg)
        self.Rs = stage(ab_deg)
        mx = ndi.maximum_filter(self.S, size=2 * int(1.5 * self.r_disc) + 1)
        y, x = np.nonzero((self.S == mx) & (self.S > 6 * self.noise) & (rr < (G_MAX + 0.5) * self.scale))
        self.I, nI = self.S[y, x], self.noise[y, x]
        y, x = y.astype(float), x.astype(float)
        for q in range(len(y)):                                            # centre of mass of the top of each peak
            i, j, h = int(y[q]), int(x[q]), max(2, int(0.6 * self.r_disc))
            c = np.clip(self.S[i - h:i + h + 1, j - h:j + h + 1] - 0.5 * self.I[q], 0, None)
            if c.shape == (2 * h + 1, 2 * h + 1):
                y[q], x[q] = np.array(ndi.center_of_mass(c)) - h + (i, j)
        o = np.argsort(-self.I)[:80]
        self.I, self.xy = self.I[o], np.stack([x[o] - self.centre[0], self.centre[1] - y[o]], 1) / self.scale     # 1/nm, y up
        self.n_spots = len(self.I)
        self.max = float(self.I.max()) if len(self.I) else 1.0
        self.low = max(FLOOR, WEAK * cover * float(P[rr < 1.3 * self.r_disc].sum()) / self.max)
        self.Ifloor = np.maximum(4 * nI[o] / self.max, self.low)
        self.noise = 4 * self.noise

    def two_rows(self):
        """Are there clear spots away from the strongest row through the beam? On a zone axis there must be."""
        if self.n_spots < 5:
            return False
        u = np.stack([np.cos(a := np.radians(np.arange(0, 180, 2.0))), np.sin(a)], 1)
        off = np.abs(self.xy @ np.stack([-u[:, 1], u[:, 0]]))                # distance of every peak from every row
        return int((off > 1.3 * self.r_disc / self.scale).sum(0).min()) >= 3

    def at(self, xy, noise=False):
        """Summed intensity (or four times its noise) at positions (1/nm, y up)."""
        return _sample(self.noise if noise else self.S, self.centre, np.stack([xy[:, 0], -xy[:, 1]], 1) * self.scale)

    def polar(self, cr):
        r = np.arange(cr.NR) / (cr.NR - 2) * G_MAX
        p = np.arange(cr.NP) * 2 * math.pi / cr.NP
        xy = np.stack([np.outer(r, np.cos(p)).ravel(), np.outer(r, np.sin(p)).ravel()], 1)
        m = np.clip(self.at(xy) - self.at(xy, True), 0, None).reshape(cr.NR, cr.NP) ** 0.25
        m[0] = 0
        return np.fft.rfft(m, axis=1)[:, :cr.KEEP]


def coarse(cr, p, n_best=40, limit=None):
    """Best orientations (crystal -> specimen) for one pattern. limit: (crystal direction, lowest and highest angle in
    degrees that it, or an equivalent one, makes with the specimen normal): what is known of how the particles lie."""
    Rs, F = cr.library()
    c = np.fft.irfft(np.einsum("drk,rk->dk", F, p.polar(cr)), cr.NP, axis=1)      # directions x in-plane angles
    if limit is not None:
        eq = np.array([Q @ limit[0] for Q in cr.symmetry()])
        tilt = math.hypot(*p.ab)
        ang = np.degrees(np.arccos(np.clip(np.abs(Rs[:, 2] @ eq.T), 0, 1)))
        c[~((ang > limit[1] - tilt) & (ang < limit[2] + tilt)).any(1)] = -1
    c = np.where((c >= np.roll(c, 1, 1)) & (c >= np.roll(c, -1, 1)), c, -1)
    out, seen = [], []
    for j in np.argsort(-c, axis=None)[:4000]:
        d, a = divmod(int(j), cr.NP)
        if c[d, a] <= 0:
            break
        R = rot(2, a * 2 * math.pi / cr.NP) @ Rs[d]
        if any(np.trace(R @ q.T) > 1 + 2 * math.cos(math.radians(2.0)) for q in seen):
            continue
        seen.append(R)
        if limit is not None:
            ang = np.degrees(np.arccos(np.clip(np.abs((p.Rs.T @ R)[2] @ eq.T), 0, 1)))
            if not ((ang >= limit[1]) & (ang <= limit[2])).any():
                continue
        out.append((float(c[d, a]), p.Rs.T @ R))
        if len(out) == n_best:
            break
    return out


CORE = 0.625                # diameter of the core over that of a core-shell particle (3 nm of shell on 16 nm)


def _mean_sin2(shape, n=400):
    """Mean of sin^2(a * t / width) over the columns of a particle, tabulated for a = 0 ... 400."""
    x = (np.arange(n) + 0.5) / n
    t = {"slab": np.ones(1), "ball": np.sqrt(x), "rod": np.sqrt(1 - x ** 2),
         "shell": np.sqrt(1 - x) - np.sqrt(np.clip(CORE ** 2 - x, 0, None))}[shape]      # column lengths / width
    return np.array([0.5 - 0.5 * np.mean(np.cos(2 * v * t)) for v in np.arange(0, 400, 0.05)])


AXIS = np.arange(0, 400, 0.05)
SHAPES = {k: _mean_sin2(k) for k in ("slab", "ball", "rod", "shell")}


class _Site:
    """Predicted spots of one pattern for orientations near R0, linear in the small rotation away from it."""

    def __init__(self, cr, p, R0, reach, strict):
        Rk = p.Rs @ R0
        b = cr.G @ Rk.T
        s = -(b[:, 2] + 0.5 * cr.lam * cr.g ** 2)
        pos = b[:, :2]
        k = (np.abs(s) < 2.0) & (np.abs(pos * p.scale) < p.half).all(1) & (np.hypot(*pos.T) > NEAR * p.r_disc / p.scale)
        self.s, self.w, self.g, pos, self.weak = s[k], cr.w[k], cr.g[k], pos[k], k.sum() < 4
        self.col, self.area = math.pi * cr.column[k], cr.area[k]
        self.n_core = int(k[cr.core].sum())                                  # the reflections of a shell come after these
        if self.weak:
            return
        # rotation vector d (specimen frame): z part of Rs (d x G0) = d . (G0 x n), n = Rs^T z
        G0 = cr.G[k] @ R0.T
        self.C = -np.cross(G0, p.Rs.T @ np.array([0, 0, 1.0]))               # ds per unit of d
        r = p.r_disc / p.scale
        _, site = np.unique(np.round(pos / max(r, 0.2)).astype(int), axis=0, return_inverse=True)
        site = site.ravel()
        sp = np.zeros((site.max() + 1, 2))
        np.add.at(sp, site, pos)
        sp /= np.bincount(site)[:, None]
        M, floor = p.at(sp), np.maximum(p.at(sp, True) / p.max, p.low)
        if strict and p.n_spots:                                           # clear spots that the model has nowhere
            far = np.sqrt(((p.xy[:, None] - sp[None]) ** 2).sum(-1)).min(1) > 1.6 * r
            M, floor = np.concatenate([M, p.I[far]]), np.concatenate([floor, p.Ifloor[far]])
        self.A = np.zeros((len(site), len(M)))
        self.A[np.arange(len(site)), site] = 1.0
        self.floor = floor
        Ml = np.log(np.clip(M / p.max, 0, 1) + floor)
        Ml -= Ml.mean()
        self.Ml = Ml / (np.linalg.norm(Ml) + 1e-9)

    def match(self, d, ts, shape, bs):
        """Correlation of the log intensities: thicknesses x rotation vectors d (n x 3), best over the fall-off."""
        out = np.full((len(ts), len(d)), -1.0)
        if self.weak:
            return out
        se = np.sqrt((self.s + d @ self.C.T) ** 2 + self.w)
        fall = [np.exp(-0.5 * b * self.g ** 2) for b in bs]
        for i, t in enumerate(ts):
            c = self.n_core
            u = self.col * t * se
            mean = np.interp(u[:, :c], AXIS, SHAPES[shape])
            if c < u.shape[1]:
                mean = np.concatenate([mean, np.interp(u[:, c:], AXIS, SHAPES["shell"])], 1)
            I = self.area * self.w / se ** 2 * mean
            for f in fall:
                Q = (I * f) @ self.A
                Q = np.log(Q + self.floor * Q.max(1, keepdims=True) + 1e-12)
                Q -= Q.mean(1, keepdims=True)
                out[i] = np.maximum(out[i], Q @ self.Ml / (np.linalg.norm(Q, axis=1) + 1e-9))
        return out


def _by_position(cr, ps, R, tol, spring):
    """Rotation that brings the predicted spots onto the clear peaks (all patterns, weighted least squares; each peak is
    given to the strongest reflection near it). Near a zone axis the positions fix only the in-plane angle, so the two
    tilts are held by a spring."""
    H, v = np.diag([spring, spring, 1e-6]), np.zeros(3)
    for p in ps:
        if not p.n_spots:
            continue
        b = cr.G @ (p.Rs @ R).T
        s = b[:, 2] + 0.5 * cr.lam * cr.g ** 2
        I = cr.w / (s ** 2 + 0.03 ** 2)
        D = np.hypot(p.xy[:, None, 0] - b[None, :, 0], p.xy[:, None, 1] - b[None, :, 1])
        j = np.where(D < tol, np.log(I)[None] - (D / tol) ** 2, -99.0).argmax(1)
        ok = D[np.arange(len(j)), j] < tol
        if not ok.any():
            continue
        q, r = b[j][ok], (p.xy - b[j][:, :2])[ok]
        w = p.I[ok] ** 0.25
        w = w / w.sum()
        zero = np.zeros(len(q))
        J = np.stack([np.stack([zero, q[:, 2], -q[:, 1]], 1), np.stack([-q[:, 2], zero, q[:, 0]], 1)], 1)       # d xy / d rotation (beam frame)
        J = J @ p.Rs                                                     # ... / d rotation (specimen frame)
        H += np.einsum("n,nci,ncj->ij", w, J, J)
        v += np.einsum("n,nci,nc->i", w, J, r)
    return small_rot(np.linalg.solve(H, v)) @ R


def refine(cr, ps, R, t, t_range, shape, steps, strict, spring=100.0):
    """Local search around R: rotation about the two in-plane axes and thickness, all patterns together."""
    best = None
    r = ps[-1].r_disc / ps[-1].scale
    for tol in (1.4, 1.0, 1.0, 0.8):
        R = _by_position(cr, ps, R, tol * r, spring)
    for step, n in steps:
        ax = np.arange(-n, n + 1) * step * 1e-3
        d = np.stack(np.meshgrid(ax, ax), -1).reshape(-1, 2)
        d = np.concatenate([d, np.zeros((len(d), 1))], 1)
        scan, bs = t is None, B_FALL
        if scan:                                                       # fringes of thick crystals need fine steps in thickness
            ts = np.linspace(*t_range, max(6, int((t_range[1] - t_range[0]) / 0.8) + 1))
            bs = B_FALL[1:2] if len(ts) > 8 else B_FALL
        else:
            ts = np.clip(t + np.array([-1.0, -0.5, 0, 0.5, 1.0]) * min(1.0, 2.0 * step), *t_range)
        m = [_Site(cr, p, R, n * step * 1e-3, strict).match(d, ts, shape, bs) for p in ps]
        co = sum(np.log(1.0005 - np.minimum(v, 1.0)) for v in m) / len(m)
        i, j = np.unravel_index(np.argmin(co), co.shape)
        R, t = small_rot(d[j]) @ R, float(ts[i])
        best = dict(R=R, t=t, cost=float(co[i, j]), score=float(min(v[i, j] for v in m)), scores=[float(v[i, j]) for v in m])
    return best


def same(cr, R1, R2, deg=1.0):
    """Are two orientations the same for the crystal's symmetry, within deg?"""
    return any(np.trace(R1 @ Q @ R2.T) > 1 + 2 * math.cos(math.radians(deg)) for Q in cr._both)


def flat_starts(cr, p, limit, t_range, shape, n_best=25):
    """Starts for a crystal that lies on a known face: the in-plane angle from the coarse search, then every tilt of the face
    normal up to limit[2] in steps of 2.5 mrad with the full model. Thick crystals need this fine step."""
    found, phis, out = coarse(cr, p, 15, limit), [], []
    z = np.array([0, 0, 1.0])
    for _, R in found:                                                 # azimuth of the equivalent axis nearest to x
        V = max((R @ Q.T for Q in cr.symmetry()), key=lambda M: 10 * (M @ limit[0] @ z) + M[0, 0])
        v = math.atan2(V[1, 0], V[0, 0])
        if all(abs(math.remainder(v - w, 2 * math.pi)) > 0.04 for w in phis):
            phis.append(v)
    base = next(V for V in ([np.eye(3)] + cr.symmetry()) if (V @ limit[0] @ z) > 0.99)
    n = int(math.radians(limit[2]) / 0.04) + 1
    ax = np.arange(-8, 8) * 2.5e-3
    d = np.stack(np.meshgrid(ax, ax), -1).reshape(-1, 2)
    d = np.concatenate([d, np.zeros((len(d), 1))], 1)
    ts = np.arange(t_range[0], t_range[1] + 0.1, 1.0)
    for phi in phis[:2]:
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                if math.hypot(i, j) > n:
                    continue
                R = small_rot([0.04 * i, 0.04 * j, 0.0]) @ rot(2, phi) @ base
                m = _Site(cr, p, R, 0.02, True).match(d, ts, shape, B_FALL[1:2])
                k, m = m.argmax(0), m.max(0)
                out += [(float(m[q]), small_rot(d[q]) @ R, float(ts[k[q]])) for q in np.argsort(-m)[:4]]
    out.sort(key=lambda v: -v[0])
    keep = []
    for _, R, t in out:
        if all(np.linalg.norm(R - q[0]) > 0.01 for q in keep):
            keep.append((R, t))
        if len(keep) == n_best:
            break
    return keep


def rod_starts(cr, ps, limit, t_range, shape, n_best=30):
    """Starts for a rod that lies on the film with its axis (limit[0]) along it. One pattern far from a zone axis shows only the
    row of spots along the rod: it says nothing of the angle about the rod. So every angle about the rod, and every tilt
    of the rod that limit allows, is compared with all patterns together, in steps of 2.5 mrad."""
    phis = []
    for p in ps:                                                       # direction of the rod in the plane
        for _, R in coarse(cr, p, 3, limit):
            v = math.atan2(*(R @ limit[0])[[1, 0]])
            if all(abs(math.remainder(v - w, math.pi)) > 0.04 for w in phis):
                phis.append(v)
    B = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])                  # c of the crystal to x
    ax, out = np.arange(-8, 8) * 2.5e-3, []
    A, C = (v.ravel() for v in np.meshgrid(ax, ax))
    ts = np.arange(t_range[0], t_range[1] + 0.1, 1.0)
    turns = np.arange(0.02, math.pi / 3 if cr.laue == "hexagonal" else math.pi, 0.04)
    dips = np.arange(-int(math.radians(90 - limit[1]) / 0.04) - 1, int(math.radians(90 - limit[1]) / 0.04) + 2) * 0.04
    for phi in phis[:2]:
        d = np.stack([A * math.cos(phi) - C * math.sin(phi), A * math.sin(phi) + C * math.cos(phi), np.zeros(len(A))], 1)
        for dip in dips:
            for turn in turns:
                R = rot(2, phi) @ rot(1, dip) @ rot(0, turn) @ B
                co = sum(np.log(1.0005 - np.minimum(_Site(cr, p, R, 0.02, True).match(d, ts, shape, B_FALL[1:2]), 1.0)) for p in ps)
                k, co = co.argmin(0), co.min(0)
                out += [(float(co[q]), small_rot(d[q]) @ R, float(ts[k[q]])) for q in np.argsort(co)[:3]]
    out.sort(key=lambda v: v[0])
    keep = []
    for _, R, t in out:
        if all(np.linalg.norm(R - q[0]) > 0.01 for q in keep):
            keep.append((R, t))
        if len(keep) == n_best:
            break
    return keep


def _rest_cost(cr, R, limit):
    """Added to the cost of a crystal that rests on a face: such a face is seldom tilted by more than a few degrees."""
    if limit is None or limit[1] > 0:
        return 0.0
    c = max(abs(float((R @ Q @ limit[0])[2])) for Q in cr.symmetry())
    return 0.1 * (math.degrees(math.acos(min(1.0, c))) / 3.0) ** 2


def find_orientation(cr, ps, t_range, shape="slab", limit=None, prior=None, strict=True, n_best=40, extra=()):
    """Orientation from all patterns together. prior: orientations to start from instead of the coarse search. Returns the
    best fit (R, t, cost, score = worst match of a pattern, scores) with "second", the best clearly different one."""
    if prior is None:
        st = []
        rod = limit is not None and limit[2] == 90.0
        if rod:
            st = rod_starts(cr, ps, limit, t_range, shape)
        for p in ps[-2:] if not rod else ():
            if limit is not None and limit[1] == 0.0:
                st += flat_starts(cr, p, limit, t_range, shape)
                continue
            st += [(R @ V, None) for _, R in coarse(cr, p, n_best if len(cr.variants) == 1 else 18, limit) for V in cr.variants]
            if cr.shell is not None:
                st += [(R @ V, None) for _, R in coarse(cr.shell, p, 10) for V in cr.shell_variants]
        first, last = ((3.0, 5), (1.5, 3)), ((0.6, 4), (0.15, 5))
    else:
        st, first, last = [(R, None) for R in prior], ((1.0, 6),), ((0.3, 4), (0.08, 5))
    st += [(R, None) for R in extra]
    flat = limit is not None and limit[1] == 0.0
    flat = flat or (limit is not None and limit[2] == 90.0)
    if flat and prior is None:                                         # fine starts; the thickness of one pattern can be wrong
        first = ((1.5, 5),)
    if len(st) > 60:                                                   # a quick look first, then the better half
        quick = [refine(cr, ps[-2:], R, None, t_range, shape, ((4.0, 2),), strict, spring=SPRING)["cost"] for R, _ in st]
        st = [st[i] for i in np.argsort(quick)[:40]]
    fits = sorted((refine(cr, ps, R, None if len(ps) > 1 else t, t_range, shape, first, strict, spring=100.0 if flat or prior else SPRING)
                  for R, t in st), key=lambda f: f["cost"] + _rest_cost(cr, f["R"], limit))
    keep = []
    for f in fits:
        if all(not same(cr, f["R"], q["R"], 0.5) for q in keep):
            keep.append(f)
        if len(keep) == 8:
            break
    fits = [refine(cr, ps, f["R"], f["t"], t_range, shape, last, strict) for f in keep]
    for f in fits:
        f["cost"] += _rest_cost(cr, f["R"], limit)
    fits.sort(key=lambda f: f["cost"])
    out = dict(fits[0])
    out["others"] = [f["R"] for f in fits]
    # the next best solution that would send the stage somewhere else
    only = limit[0] if limit is not None and limit[1] == 0.0 else None
    goal = nearest_zone(cr, out["R"], ps[-1].ab, only)
    out["second"] = next((f for f in fits[1:] if not same(cr, f["R"], out["R"], 0.7)
                          and np.hypot(*np.subtract(nearest_zone(cr, f["R"], ps[-1].ab, only)[:2], goal[:2])) > 0.5), None)
    return out


def next_fit(cr, ps, t_range, shape, last, limit=None, strict=True, margin=0.8):
    """Fit after a new pattern: near the last sure orientation first; if that does not match, everything again from the
    coarse search with all patterns. "gap" is the cost of the second solution over the best one, "sure" a verdict."""
    if last is not None and last["sure"]:
        near = [p for p in ps if np.hypot(*np.subtract(p.ab, ps[-1].ab)) < 1.0][-3:]        # the patterns close to this tilt
        f = refine(cr, near, last["R"], None, t_range, shape, ((1.5, 6), (0.4, 4), (0.1, 5)), strict)
        if f["scores"][-1] > 0.9:
            return dict(f, gap=last["gap"], sure=True)
    f = find_orientation(cr, ps, t_range, shape, limit, strict=strict, extra=last.get("others", [last["R"]]) if last else ())
    f["gap"] = 9.0 if f["second"] is None else f["second"]["cost"] - f["cost"]
    f["sure"] = f["gap"] > margin and f["score"] > 0.7
    return f


def nearest_zone(cr, R, ab_deg, only=None, limits=(60.0, 28.0)):
    """Zone axis [uvw] (indices up to 3, spots in two directions) that the stage reaches with the least tilt. Returns (alpha, beta
    (deg), uvw, angle (mrad) between it and the beam now). only: this axis and its equivalents alone."""
    v = cr.zdir @ R.T                                                  # specimen frame
    a = np.arctan2(v[:, 1], v[:, 2])
    z = v[:, 1] * np.sin(a) + v[:, 2] * np.cos(a)
    b = -np.arctan2(v[:, 0], z)
    ang = np.arccos(np.clip(v @ (stage(ab_deg).T @ np.array([0, 0, 1.0])), -1, 1))
    a, b = np.degrees(a), np.degrees(b)
    allowed = cr.clear
    if only is not None:                                               # the axis across the face on which the crystal rests
        allowed = np.max([np.abs(cr.zdir @ (Q @ only)) for Q in cr.symmetry()], 0) > 0.9999
    ang = np.where(allowed & (np.abs(a) < limits[0]) & (np.abs(b) < limits[1]), ang, 9.0)
    k = int(np.argmin(ang))
    return float(a[k]), float(b[k]), cr.zones[k].tolist(), float(ang[k] * 1e3)

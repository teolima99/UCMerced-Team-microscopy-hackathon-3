"""Challenge 3.11: find a nanoparticle, set the eucentric height, tilt it to the nearest zone axis, record HRTEM.

Only vendor AutoScript calls and the frames they return are used. No ground truth of the twin is read.

    run(microscope, sample, out_dir) -> {"images": [...], "log": [...]}

Order of the run
  1. beam: the lit disc is found on the fluorescent screen (Flucam) and centred with the beam shift; its radius
     against the C2 intensity gives the crossover, so that later a disc of any radius can be asked for;
  2. zero tilt, then eucentric height: the picture moves by 2 x beam tilt x defocus between two beam tilts; the
     defocus measured this way is removed with stage Z, the objective at eucentric focus;
  3. search: likely places in a 28.5 kx frame, at each of them the objects in a 94 kx frame (search.py);
  4. test: nano-beam diffraction of the object. If its spots do not fit the crystal that is looked for, the object is
     left (carbon, another particle, nothing) and the next one is tried;
  5. orientation from the spots (orient.py), the stage tilts to the nearest zone axis that it can reach, new pattern,
     until the axis is on the beam; the particle is re-centred after each step. A particle that is lost, or whose
     later patterns do not fit, is also left for the next one;
  6. HRTEM at 660 kx at Scherzer defocus.
  7. the particle is centred again and the image taken again: the stage drifts during the first one.
Every BM-Ceta exposure is chosen from the dose rate estimated on the Flucam (screen current / lit area).
"""
import math
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, Point, StagePosition

import orient
import search
import zone

E = 1.602176634e-19
FULL_WELL = 2500.0          # e per native pixel and frame (challenge text)
DAMAGE = 1e5                # e per native pixel and second (challenge text)
NATIVE = 4096               # BM-Ceta native pixels across
SETTLE = 0.15               # s after a change of the optics, before the next frame
CS_M = 1.3e-3               # spherical aberration of the twin's Titan (kit README, instrument line)

CS_SHIFT = 0.0              # on a real column 1: spherical aberration moves the picture of a beam tilted by tau as a
                            # defocus Cs tau^2 (21 nm at 4 mrad) would; the twin does not model this movement


def wavelength_m(volts):
    return 12.2643e-10 / math.sqrt(volts * (1 + 0.97845e-6 * volts))


class NoContrast(RuntimeError):
    """Nothing in the field that a registration could hold on to."""


class Scope:
    def __init__(self, m, out_dir, verbose=True):
        self.m, self.out = m, Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.events = []
        self.verbose = verbose
        self.n_ceta = self.n_flu = self.n_moves = 0
        self.current = None     # last screen current (A) of the whole beam
        self.J_stage = None     # 2x2: picture movement (nm, frame x/y) per stage movement (nm)
        self.rate_cap = 0.3 * DAMAGE
        self.exposure = self.rate = None
        self.bt0 = None
        self.bs_wide = None
        self.lens_m = 0.0
        self.i_nano = None              # C2 intensity of the small disc (spot 9)
        self.bs_nano = self.pivot = self.rod = self.target = self.look = None
        self.k_pattern = -1
        self.cl = None
        self.r_direct = None            # radius of the central disc times the camera length, from the first pattern
        self.axis_28 = np.zeros(2)
        self.direct = {}                # camera length -> (centre, radius) of the transmitted disc
        try:
            self.lam_m = wavelength_m(float(m.optics.acceleration_voltage))
        except Exception:
            self.lam_m = wavelength_m(300e3)

    # ------------------------------------------------------------------ small things
    def time(self):
        return time.time() - self.t0

    def log(self, text):
        self.events.append("%6.1f s  %s" % (time.time() - self.t0, text))
        if self.verbose:
            print(self.events[-1], flush=True)

    def set_mag(self, nominal):
        mags = [v for v in self.m.optics.magnification.available_values]
        first = mags[:next((i for i in range(1, len(mags)) if mags[i].nominal < mags[i - 1].nominal), len(mags))]
        self.m.optics.magnification.value = min(first, key=lambda v: abs(math.log(v.nominal / nominal)))

    def set_lens(self, defocus_m):
        """Objective defocus knob; the value is remembered here instead of being read back."""
        self.lens_m = float(defocus_m)
        self.m.optics.focusing.tem.defocus = self.lens_m
        time.sleep(SETTLE)

    def imaging(self):
        if self.m.optics.projector_mode != ProjectorMode.IMAGING:
            self.m.optics.projector_mode = ProjectorMode.IMAGING

    def screen(self, inserted):
        s = self.m.detectors.screen
        (s.insert if inserted else s.retract)()

    def flu(self, exposure=0.02, n=512):
        """Flucam frame (safe for any beam), exposure reduced until it does not clip. Returns (data, pixel m)."""
        self.screen(True)
        for _ in range(6):
            f = self.m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, exposure)
            self.n_flu += 1
            d = f.data.astype(float)
            if d.max() < 60000 or exposure <= 2e-4:
                break
            exposure /= 8
        return d, f.metadata.binary_result.pixel_size.x

    # ------------------------------------------------------------------ the beam
    def beam_disc(self, exposure=0.02):
        """Lit area on the Flucam in imaging: centroid (nm from the field centre, x right, y down), equivalent
        radius (nm), field (nm), whether it touches the frame edge, and the lit fraction of the frame (the round
        screen fills 0.79 of it). None if nothing is lit."""
        self.imaging()
        for ex in (exposure, exposure * 10, exposure * 100):
            d, px = self.flu(ex)
            bg = np.percentile(d, 2)
            sm = ndi.uniform_filter(d - bg, 9)
            if np.percentile(sm, 99.5) > 12:
                break
        else:
            return None
        mk = sm > 0.4 * np.percentile(sm, 99.5)
        lab, k = ndi.label(mk)
        if k > 1:                                                  # the beam, not the glow of the screen rim
            mk = lab == (1 + int(np.argmax(ndi.sum(mk, lab, range(1, k + 1)))))
        if mk.sum() < 6:
            return None
        ys, xs = np.nonzero(mk)
        n = d.shape[0]
        rr = np.hypot(xs - (n - 1) / 2, ys - (n - 1) / 2)
        edge = bool((rr > 0.47 * n).mean() > 0.01)                 # the screen is a circle of about half the frame
        nm = px * 1e9
        return dict(c=np.array([xs.mean() - (n - 1) / 2, ys.mean() - (n - 1) / 2]) * nm,
                    r=math.sqrt(mk.sum() / math.pi) * nm, field=n * nm, edge=edge, lit=float(mk.mean()))

    def shift_beam(self, d_nm):
        """Move the disc by d_nm (frame x, y) with the beam shift (measured on the twin: x as the frame, y up)."""
        bs = self.m.optics.deflectors.beam_shift
        self.m.optics.deflectors.beam_shift = Point(bs.x + d_nm[0] * 1e-9, bs.y - d_nm[1] * 1e-9)

    def centre_beam(self, target_nm=(0.0, 0.0), tol=0.03, tries=8):
        """Centre a disc smaller than the screen on target_nm."""
        b = None
        for _ in range(tries):
            b = self.beam_disc()
            if b is None:
                raise RuntimeError("no beam on the screen")
            off = b["c"] - np.asarray(target_nm)
            if np.hypot(*off) < max(tol * b["field"], 0.15 * b["r"]) and not b["edge"]:
                break
            self.shift_beam(-off * (1.6 if b["edge"] else 1.0))    # a clipped disc: its centroid under-reads
        return b

    def find_beam(self):
        """Low magnification: bring the disc to the centre while condensing it."""
        self.set_mag(8300)
        for iv in (0.62, 0.58):
            self.m.optics.intensity = iv
            b = self.centre_beam()
        self.log("beam centred at 8.3 kx (radius %.0f nm at intensity %.2f)" % (b["r"], iv))

    def flood(self, intensity, tries=4):
        """A beam that covers the whole screen at this magnification; pushed to the centre if it does not."""
        self.m.optics.intensity = float(intensity)
        for k in range(tries):
            b = self.beam_disc()
            if b is None and k < tries - 1:                     # it left the screen: caught again at low magnification
                mag = self.m.optics.magnification.value
                self.find_beam()
                self.m.optics.magnification.value = mag
                self.m.optics.intensity = float(intensity)
                continue
            if b is None:
                raise RuntimeError("no beam on the screen")
            if b["lit"] > 0.7:
                return b
            self.shift_beam(-1.6 * b["c"])
        self.log("flood: the beam covers only %.2f of the frame" % b["lit"])
        return b

    def dose_rate(self, b=None):
        """e per native BM-Ceta pixel and second in imaging: screen current / lit area (the Flucam frame and the
        BM-Ceta frame show the same field)."""
        b = b or self.beam_disc()
        cur = float(self.m.detectors.screen.measure_current())
        self.current = cur
        return cur / E / (max(b["lit"], 1e-4) * NATIVE ** 2), b

    def set_exposure(self, b=None, want_e=300.0, max_exposure=1.0):
        """Exposure time from the dose rate seen on the Flucam (b: a beam_disc just measured), no BM-Ceta frame."""
        rate, b = self.dose_rate(b)
        if rate > self.rate_cap:
            raise RuntimeError("beam too intense for the BM-Ceta (%.3g e/px/s): spread it first" % rate)
        self.exposure = float(np.clip(min(want_e, 0.4 * FULL_WELL) / max(rate, 1e-9), 0.01, max_exposure))
        self.rate = rate

    def ceta(self, n=1024, want_e=300.0, max_exposure=1.0, check=True):
        """BM-Ceta image. The exposure comes from the dose rate seen on the Flucam: want_e electrons per native
        pixel, never above 40 % of the full well per frame, and no frame at all above the rate cap. check=False
        reuses the last exposure (same magnification, same beam)."""
        if check or self.exposure is None:
            self.set_exposure(None, want_e, max_exposure)
        self.screen(False)
        img = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, self.exposure)
        self.n_ceta += 1
        return img.data.astype(float), img.metadata.binary_result.pixel_size.x * 1e9

    # ------------------------------------------------------------------ eucentric height and focus
    def tilt_shift(self, tau, n=1024, max_px=None):
        """Picture movement (nm, frame x/y) between beam tilts +tau and -tau (rad): 2 tau times the defocus."""
        d = self.m.optics.deflectors
        if self.bt0 is None:                                   # read once: later read-backs were not reliable
            self.bt0 = d.beam_tilt
        b0, fr = self.bt0, []
        for sign in (1, -1):
            d.beam_tilt = Point(b0.x + sign * tau, b0.y)
            time.sleep(SETTLE)
            img, px = self.ceta(n, check=False)
            fr.append(img)
        d.beam_tilt = b0
        time.sleep(SETTLE)
        a, b = fr
        return zone.frame_shift(a, b, max_px) * px

    def measure_pivot(self, tau):
        """The beam walks off when it is tilted (pivot points not aligned): nm on the specimen per rad of beam tilt
        along x and y, seen at 28.5 kx with a small disc. tilt_pairs then takes it back with the beam shift."""
        d = self.m.optics.deflectors
        self.set_mag(28500)
        self.pivot = []
        for ax in (0, 1):
            c = []
            for sign in (1, -1):
                d.beam_tilt = Point(self.bt0.x + sign * tau * (ax == 0), self.bt0.y + sign * tau * (ax == 1))
                time.sleep(SETTLE)
                c.append(self.spot()["c"])
            self.pivot.append((c[0] - c[1]) / (2 * tau))
        d.beam_tilt = self.bt0
        self.log("the beam walks %.0f and %.0f nm per mrad of beam tilt along x and y" % tuple(1e-3 * np.hypot(*p) for p in self.pivot))

    def defocus_bracket(self, tau, d_m, n=1024, max_px=None, tries=3):
        """Defocus (nm, the sign of the objective knob) at the present setting. In focus a thin particle has
        too little contrast for a registration, so the tilt pair is taken with the objective d_m below and d_m
        above the present setting, where Fresnel fringes outline everything. The knob itself is the ruler:
        the movement per nm is the difference of the two, the defocus is where their mean falls on that line.
        Geometry says the picture moves 2 tau per unit of defocus: a pair that disagrees with that by more than
        a quarter is a failed registration and is taken again."""
        f = self.m.optics.focusing.tem
        d0 = self.lens_m
        best = None
        for _ in range(tries):
            f.defocus = d0 - d_m
            time.sleep(SETTLE)
            s_lo = self.tilt_shift(tau, n, max_px)
            f.defocus = d0 + d_m
            time.sleep(SETTLE)
            s_hi = self.tilt_shift(tau, n, max_px)
            f.defocus = d0
            time.sleep(SETTLE)
            g = (s_hi - s_lo) / (2 * d_m * 1e9)
            gn = float(np.hypot(*g))
            df = float(0.5 * (s_hi + s_lo) @ g / max(g @ g, 1e-12))
            if best is None or abs(gn / (2 * tau) - 1) < abs(best[1] / (2 * tau) - 1):
                best = (df, gn)
            if abs(gn / (2 * tau) - 1) < 0.25:
                return df, gn, True
            self.log("defocus measurement rejected (picture moved %.4f per nm, expected %.4f)" % (gn, 2 * tau))
        return best[0], best[1], False

    def eucentric(self):
        """Stage Z until the specimen is in focus with the objective at eucentric focus (defocus 0). The stage is
        at zero tilt here, so the change of height does not move the picture."""
        self.set_lens(0.0)
        stage = self.m.specimen.stage
        df = None
        for k, (tau, d_m, tol) in enumerate(((2e-3, 6e-6, 800.0), (4e-3, 4e-6, 350.0), (4e-3, 4e-6, 350.0), (4e-3, 4e-6, 350.0))):
            df, g, ok = self.defocus_bracket(tau, d_m, 512 if k == 0 else 1024)
            if not ok:
                raise NoContrast("defocus could not be measured (no contrast in the field?)")
            self.log("defocus %.0f nm (picture moves %.4f nm per nm at %.0f mrad; expected %.4f)" % (df, g, tau * 1e3, 2 * tau))
            if abs(df) < tol:
                if k > 0:
                    break
                continue
            stage.absolute_move(StagePosition(z=stage.position.z - df * 1e-9))
            self.n_moves += 1
        return df

    def tilt_pairs(self, tau, defocus_m):
        """Picture movement (nm, frame x/y) between +tau and -tau for a beam tilt along x and along y (columns), at
        one objective setting. The first frame is taken again at the end, so that a steady drift is taken out."""
        d = self.m.optics.deflectors
        self.set_lens(defocus_m)
        b0, bs = self.bt0, d.beam_shift
        seq = ((1, 0), (-1, 0), (0, -1), (0, 1), (1, 0))
        fr, t = [], []
        for u in seq:
            d.beam_tilt = Point(b0.x + u[0] * tau, b0.y + u[1] * tau)
            c = tau * (u[0] * self.pivot[0] + u[1] * self.pivot[1])
            d.beam_shift = Point(bs.x - c[0] * 1e-9, bs.y + c[1] * 1e-9)
            time.sleep(SETTLE)
            img, px = self.ceta(512, check=False)
            fr.append(img)
            t.append(time.time())
        d.beam_tilt, d.beam_shift = b0, bs
        pos = np.array([zone.frame_shift(fr[0], f) * px if k else np.zeros(2) for k, f in enumerate(fr)])
        A = np.array([[1.0, 0.5 * u[0], 0.5 * u[1], v - t[0]] for u, v in zip(seq, t)])
        return np.linalg.lstsq(A, pos, rcond=None)[0][1:3].T

    def focus_to(self, target_nm, tau=4e-3, d_m=1e-6, tries=3):
        """Defocus to target_nm (Scherzer) at the present magnification, from beam tilts along x and y: their mean is
        free of the two-fold astigmatism. The objective knob is the ruler (d_m below and above the present setting),
        and the last step is made with it. Returns the defocus found (nm)."""
        l0 = self.lens_m
        for _ in range(tries):
            lo, hi = self.tilt_pairs(tau, l0 - d_m), self.tilt_pairs(tau, l0 + d_m)
            G = (hi - lo) / (2 * d_m * 1e9)                      # picture nm per nm of defocus, per tilt direction
            size = math.sqrt(abs(np.linalg.det(G))) / (2 * tau)
            if 0.9 < size < 1.1:
                est = 0.5 * np.trace(np.linalg.solve(G, 0.5 * (lo + hi))) - CS_SHIFT * CS_M * tau ** 2 * 1e9
                self.log("focus: defocus %.0f nm, moved to %.0f nm" % (est, target_nm))
                self.set_lens(l0 + (target_nm - est) * 1e-9)
                return est
            self.log("focus: the picture moves %.2f of the expected amount, measured again" % size)
        self.set_lens(l0)
        return None

    # ------------------------------------------------------------------ particles
    @staticmethod
    def particles(img, px_nm, size_nm=(6.0, 40.0)):
        """Dark compact objects: list of dicts (x, y in nm from the frame centre, x right, y down; size; contrast)."""
        n = img.shape[0]
        flat = img / np.maximum(ndi.gaussian_filter(img, 60.0 / px_nm), 1e-6)
        s1 = max(1.0, 4.0 / px_nm)
        band = ndi.gaussian_filter(flat, s1) - ndi.gaussian_filter(flat, 4 * s1)
        sig = 1.4826 * np.median(np.abs(band - np.median(band)))
        mk = band < -5 * sig
        lab, k = ndi.label(mk)
        out = []
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            m = lab[sl] == i
            area = m.sum() * px_nm ** 2
            h, w = m.shape
            d = math.sqrt(area)
            if not (size_nm[0] <= d <= size_nm[1]) or max(h, w) > 2.5 * min(h, w) or max(h, w) * px_nm > 1.8 * size_nm[1]:
                continue                                           # strands are long, cubes are compact
            cy, cx = ndi.center_of_mass(m)
            out.append(dict(x=(sl[1].start + cx - (n - 1) / 2) * px_nm, y=(sl[0].start + cy - (n - 1) / 2) * px_nm,
                            size=d, contrast=float(-band[sl][m].min() / sig)))
        return out

    def move_picture(self, d_nm):
        """Move the stage so that the picture content moves by d_nm (frame x, y)."""
        J = self.J_stage if self.J_stage is not None else np.eye(2)
        d = np.linalg.solve(J, np.asarray(d_nm, float))
        p = self.m.specimen.stage.position
        self.m.specimen.stage.absolute_move(StagePosition(x=p.x + d[0] * 1e-9, y=p.y + d[1] * 1e-9))
        self.n_moves += 1
        return d

    def calibrate_stage(self, n=512):
        """Picture movement per stage movement from two test moves, by cross-correlation of whole frames."""
        a, px = self.ceta(n, check=False)
        step = 0.12 * n * px
        J = []
        p0 = self.m.specimen.stage.position
        for dx, dy in ((step, 0.0), (0.0, step)):
            self.m.specimen.stage.absolute_move(StagePosition(x=p0.x + dx * 1e-9, y=p0.y + dy * 1e-9))
            self.n_moves += 1
            b, _ = self.ceta(n, check=False)
            J.append(zone.frame_shift(a, b) * px / step)
        self.m.specimen.stage.absolute_move(StagePosition(x=p0.x, y=p0.y))
        self.n_moves += 1
        J = np.array(J).T
        size = np.linalg.norm(J, axis=0)
        if not (0.5 < size.min() and size.max() < 1.3):
            raise NoContrast("the stage could not be calibrated here (picture moves %.2f and %.2f nm per nm)" % tuple(size))
        self.J_stage = J
        self.log("stage response (picture nm per stage nm): %s" % np.round(self.J_stage, 3).tolist())

    def bring_to_centre(self, target_nm, tol_nm=25.0, tries=5):
        """Bring the point target_nm of the present frame to the centre with the stage. The stage does not go
        exactly where it is sent, so what each move really did is read from the registration of the frame before
        and the frame after it (the caller keeps the picture under focus, where it has contrast)."""
        t = np.asarray(target_nm, float)
        a, px = self.ceta(check=False)
        for _ in range(tries):
            if np.hypot(*t) < tol_nm:
                break
            moved = self.move_picture(-t)
            b, _ = self.ceta(check=False)
            got = zone.frame_shift(a, b) * px
            if np.hypot(*moved) > 50 and np.hypot(*(got + t)) < 0.6 * np.hypot(*t):
                self.J_stage = self.J_stage + 0.7 * np.outer(got - self.J_stage @ moved, moved) / (moved @ moved)
            t = t + got
            a = b
        return t

    # ------------------------------------------------------------------ nano-beam diffraction
    def set_c2(self, name):
        c2 = self.m.optics.aperture_mechanisms.get_mechanism("C2")
        c2.aperture = next(a for a in c2.apertures if a.name.split()[0] == name)

    def spot(self, n=512):
        """Small disc on the Flucam: centroid (nm from the field centre, x right, y down), semi-axes of the ellipse
        (nm) and the astigmatism vector (a - b)(cos 2 phi, sin 2 phi), which is linear in the stigmator setting."""
        ex = 0.02
        for _ in range(4):
            d, px = self.flu(ex, n)
            sm = ndi.gaussian_filter(d, 1.5)                        # no offset: the disc may fill the frame
            if sm.max() > 60 or ex >= 1.0:
                break
            ex = min(1.0, ex * 8)
        if sm.max() < 15:
            return None
        lab, k = ndi.label(sm > 0.5 * sm.max())
        mk = lab == (1 + int(np.argmax(ndi.sum(sm, lab, range(1, k + 1)))))
        y, x = np.nonzero(mk)
        nm = px * 1e9
        cov = np.cov(np.stack([x, y])) if len(x) > 3 else np.eye(2) * 0.25
        w, v = np.linalg.eigh(cov)
        ab = 2 * np.sqrt(np.maximum(w, 1e-6)) * nm                 # uniform ellipse: semi-axis = 2 standard deviations
        phi = math.atan2(v[1, 1], v[0, 1])
        c = np.array([x.mean(), y.mean()]) - (n - 1) / 2
        return dict(c=c * nm, a=float(ab[1]), b=float(ab[0]), field=n * nm,
                    stig=(ab[1] - ab[0]) * np.array([math.cos(2 * phi), math.sin(2 * phi)]),
                    edge=bool((np.hypot(x - n / 2, y - n / 2) > 0.48 * n).any()))

    def centre_spot(self, target_nm=(0.0, 0.0), tol_nm=3.0, tries=8):
        for _ in range(tries):
            b = self.spot()
            if b is None:
                raise RuntimeError("no beam on the screen")
            off = b["c"] - np.asarray(target_nm, float)
            if np.hypot(*off) < tol_nm and not b["edge"]:
                break
            self.shift_beam(-off * (1.6 if b["edge"] else 1.0))
        return b

    def nano_beam(self, radius_nm=18.0):
        """A round beam of radius_nm on the field centre at 94 kx, with spot 9 and the 50 um C2 aperture: 9 times
        less current and a 3 times finer cone than the 150 um one, so the central disc of the pattern stays
        below 2e4 e/px/s at every C2 intensity. First call: condenser stigmator, crossover, beam radius."""
        m = self.m
        self.imaging()
        if m.optics.spot_size_index != 9:
            self.bs_wide = m.optics.deflectors.beam_shift          # to come back to the wide beam of spot 3
            m.optics.spot_size_index = 9
            self.set_c2("50")
            if self.bs_nano is not None:
                m.optics.deflectors.beam_shift = self.bs_nano
        if self.i_nano is None:
            def crossover(points):                                 # the radius is linear in the distance to crossover
                r = []
                for v in points:
                    m.optics.intensity = float(v)
                    q = self.centre_spot(tol_nm=0.02 * 60e6 / mag)
                    r.append(0.5 * (q["a"] + q["b"]))
                k, c = np.polyfit(points, r, 1)
                return float(k), float(-c / k)

            m.optics.intensity = 0.53
            for mag in (8300, 28500):                              # the small spot comes out elsewhere (gun shift)
                self.set_mag(mag)
                self.centre_spot(tol_nm=0.02 * 60e6 / mag)
            # condenser stigmator: far from crossover (a disc of about 400 nm: no line focus is crossed) the vector
            # (a - b)(cos 2 phi, sin 2 phi) is linear in the stigmator setting
            stig = m.optics.stigmators
            m.optics.intensity = 0.525
            b = self.centre_spot(tol_nm=40.0)
            s0, cols = stig.condenser_stigmator, []
            for dx, dy in ((0.15, 0.0), (0.0, 0.15)):
                stig.condenser_stigmator = Point(s0.x + dx, s0.y + dy)
                cols.append((self.spot()["stig"] - b["stig"]) / 0.15)
            M = np.array(cols).T

            def correct_stigmator(b):
                d = -np.linalg.solve(M, b["stig"])
                s0 = stig.condenser_stigmator
                stig.condenser_stigmator = Point(s0.x + float(d[0]), s0.y + float(d[1]))
                q = self.centre_spot(tol_nm=0.02 * 60e6 / mag)
                self.log("condenser stigmator: disc %.0f x %.0f nm -> %.0f x %.0f nm" % (b["a"], b["b"], q["a"], q["b"]))

            stig.condenser_stigmator = s0                          # the test steps are taken back
            correct_stigmator(b)
            k, i0 = crossover((0.525, 0.510))
            mag = 94000
            self.set_mag(mag)
            m.optics.intensity = i0 + 120.0 / k
            correct_stigmator(self.centre_spot())
            k, i0 = crossover(i0 + np.array([120.0, 80.0, 45.0]) / k)
            self.i_nano = i0 + radius_nm / k
            self.i_cross, self.nm_per_i = i0, 3 * k                # 3: the 150 um aperture instead of the 50 um one
            self.log("crossover at intensity %.4f; %.0f nm of radius per 0.01" % (i0, 0.01 * k))
        self.set_mag(94000)
        m.optics.intensity = self.i_nano
        b = self.centre_spot(tol_nm=2.0)
        self.bs_nano = m.optics.deflectors.beam_shift
        self.log("nano-beam: %.0f x %.0f nm, %.1f nm from the centre" % (b["a"], b["b"], np.hypot(*b["c"])))
        return b

    def wide_beam(self, intensity):
        """Back to spot 3, the 150 um aperture and a beam that covers the screen."""
        self.imaging()
        if self.m.optics.spot_size_index != 3:
            self.m.optics.spot_size_index = 3
            self.set_c2("150")
            if self.bs_wide is not None:
                self.m.optics.deflectors.beam_shift = self.bs_wide
        return self.flood(intensity)

    def condense(self, radius_nm):
        """Spot 3 and the 150 um aperture: a disc of radius_nm on the field centre (magnification set to 94 kx). The
        beam wanders while it is condensed (C2 aperture off the axis), so it is caught at 28.5 kx first."""
        for mag, r, tol in ((28500, 500.0, 40.0), (94000, radius_nm, 8.0)):
            self.set_mag(mag)
            self.m.optics.intensity = self.i_cross + r / self.nm_per_i
            b = self.centre_spot(tol_nm=tol)
        self.log("beam condensed to %.0f x %.0f nm" % (b["a"], b["b"]))

    def set_cl(self, metres):
        cls = list(self.m.optics.camera_length.available_values)
        v = min(cls, key=lambda c: abs(math.log(c.nominal / metres)))
        self.m.optics.camera_length.value = v
        return v.nominal

    def diffraction_rate(self):
        """Dose rate (e per native pixel and second) of the central disc at camera length 1 m, from the Flucam: screen
        current / disc area. Measured at about 300 mm, because the estimate is wrong elsewhere: at long camera
        lengths the disc leaves the screen (projector and beam tilt are not aligned) and the current drops to
        nothing; below 200 mm the phosphor blur is wider than the disc."""
        n = 1024
        for want in (0.295, 0.235):
            cl = self.set_cl(want)
            time.sleep(SETTLE)
            ex = 0.01
            for _ in range(4):
                d, px = self.flu(ex, n)
                sm = ndi.gaussian_filter(d - np.median(d), 1.0)
                if sm.max() > 100 or ex >= 1.0:
                    break
                ex = min(1.0, ex * 6)
            mk = sm > 0.5 * sm.max()
            lab, k = ndi.label(mk)
            big = 1 + int(np.argmax(ndi.sum(sm, lab, range(1, k + 1))))
            y, x = np.nonzero(lab == big)
            away = np.hypot(x - n / 2, y - n / 2).max() / (n / 2)
            cur = float(self.m.detectors.screen.measure_current())
            if sm.max() > 30 and away < 0.95 and cur > 1e-13:
                r = math.sqrt(len(x) / math.pi) * NATIVE / n
                if self.r_direct is None:
                    self.r_direct = r * cl
                elif r * cl > 1.15 * self.r_direct:              # the same beam has the same disc: something else is lit too
                    self.log("the lit area on the screen is too large for the disc (%.0f px, expected %.0f)" % (r, self.r_direct / cl))
                    r = self.r_direct / cl
                field = px * n * self.lam_m * 1e3 * cl              # mrad across the screen at 1 m (the pixel is in 1/m)
                return 1.3 * cur / E / (math.pi * r * r) * cl ** 2, field, r, cur      # 1.3: margin, see README
        raise RuntimeError("the central disc is not on the screen: no dose estimate, no exposure")

    def pattern(self, n=1024, frames=18, field_mrad=108.0):
        """Diffraction pattern on the BM-Ceta; camera length and exposure are chosen so that the central disc stays
        below 35 % of the full well and 30 % of the damage rate. Returns (pattern, mrad per pixel)."""
        m = self.m
        self.screen(True)
        m.optics.projector_mode = ProjectorMode.DIFFRACTION
        rate1, field1, r, cur = self.diffraction_rate()
        cls = [c.nominal for c in m.optics.camera_length.available_values]
        ok = [c for c in cls if rate1 / c ** 2 < self.rate_cap and field1 / c >= 52.0]
        if not ok:
            raise RuntimeError("central disc too intense at every useful camera length")
        want = min(ok, key=lambda c: abs(math.log(field1 / c / field_mrad)))
        if self.cl is not None and rate1 / self.cl ** 2 < 1.2 * self.rate_cap:
            want = self.cl                                        # the same length for all patterns: the same direct beam
        cl = self.set_cl(want)
        rate, field = rate1 / cl ** 2, field1 / cl
        self.cl = cl
        ex = float(np.clip(0.35 * FULL_WELL * frames / rate, 0.01, 4.0))
        self.screen(False)
        st = CameraAcquisitionSettings(camera_detector=CameraType.BM_CETA, size=n, exposure_time=ex,
                                       frame_combining=frames)
        P = m.acquisition.acquire_camera_image_advanced(st).data.astype(float)
        self.n_ceta += 1
        self.log("pattern: %.3g nA, camera length %.0f mm, %.0f mrad across, at most %.2g e/px/s, %.2f s in %d frames" % (
            cur * 1e9, cl * 1e3, field, rate, ex, frames))
        return P, field / n

    def align_rotation_centre(self, u1_m=3e-6, u2_m=9e-6):
        """Beam tilt to the axis: off the axis the picture moves sideways with focus, by the tilt (rad) times the
        change of focus. Without this step the beam, and so the zone axis found with it, is a few mrad off."""
        d = self.m.optics.deflectors
        if self.bt0 is None:
            self.bt0 = d.beam_tilt

        def walk():
            fr = []
            for u in (u1_m, u2_m):
                self.set_lens(-u)
                a, px = self.ceta(512, check=False)
                fr.append(a)
            return zone.frame_shift(fr[0], fr[1]) * px * 1e-9 / (u1_m - u2_m) * 1e3         # mrad

        w = walk()
        b0 = self.bt0
        safe = b0
        cols = []
        for dx, dy in ((3e-3, 0.0), (0.0, 3e-3)):
            d.beam_tilt = Point(b0.x + dx, b0.y + dy)
            cols.append((walk() - w) / 3.0)
        M = np.array(cols).T
        for _ in range(2):
            dt = -np.linalg.solve(M, w) * 1e-3
            self.bt0 = Point(self.bt0.x + float(dt[0]), self.bt0.y + float(dt[1]))
            d.beam_tilt = self.bt0
            w0, w = w, walk()
            self.log("rotation centre: beam tilt off the axis %.2f -> %.2f mrad" % (np.hypot(*w0), np.hypot(*w)))
            if np.hypot(*w) < 0.2:
                break
        self.set_lens(0.0)
        if np.hypot(*w) > 0.5 or math.hypot(self.bt0.x - safe.x, self.bt0.y - safe.y) > 12e-3:
            self.bt0 = safe                                                # a failed registration, not a real tilt
            d.beam_tilt = safe
            raise NoContrast("the rotation centre could not be measured here")


WIDE = 0.53                 # C2 intensity of the beam that covers the screen at 94 kx
MATCH = 0.75                # a pattern that matches the crystal less than this is not from it (set on practice runs)
UNDER = 2e-6                # m under focus of the pictures at 94 kx in which particles are found and followed
TIME_LIMIT = 1500.0         # s: no new object after this

# What is known of each specimen from its name: the crystal, how its particles look (square outline, compact dark object,
# long rod), their columns along the beam, sizes (nm) that are accepted, thickness for a given width.
# lies: crystal direction and the range of its angle with the specimen normal. far: looked for at 28.5 kx already.
FLAT = (np.array([0, 0, 1.0]), 0.0, 10.0)
SPECIMENS = {
    "MgO_small_cubes": dict(crystal="MgO", look="square", shape="slab", sizes=(8, 10, 12, 14, 16, 18, 20), thick=(0.75, 1.3), lies=FLAT),
    "MgO_cubes_on_lacey": dict(crystal="MgO", look="square", shape="slab", sizes=(12, 15, 18, 21, 25, 29, 34, 40), thick=(0.75, 1.3), lies=FLAT),
    "MgO_Au_ZnO_powder": dict(crystal="MgO", look="square", shape="slab", sizes=(21, 25, 29, 34, 40), thick=(0.75, 1.3), lies=FLAT),
    "Au_on_holey_carbon": dict(crystal="Au", look="compact", shape="ball", sizes=(7, 20), thick=(0.6, 1.3)),
    "FeOx_core_shell": dict(crystal="Fe2O3", strict=False, look="compact", shape="ball", sizes=(10, 28), thick=(0.8, 1.25)),
    "Ag_nanoprisms": dict(crystal="Ag", look="compact", shape="slab", sizes=(25, 90), thick=None, t=(4.0, 14.0), far=True),
    "needles_on_holey": dict(crystal="ZnO", look="rod", shape="rod", sizes=(10, 60), thick=(0.95, 1.25), far=True,
                             lies=(np.array([0, 0, 1.0]), 80.0, 90.0), patterns=16, margin=1.5, apart=200.0),
}


class NextObject(Exception):
    """This object is not the crystal that is looked for, or it was lost: try another one."""


def picture(S, under=UNDER):
    """Frame at the present magnification with the objective under focus by under (m); the focus is put back."""
    l0 = S.lens_m
    S.set_lens(l0 - under)
    img, px = S.ceta(check=False)
    S.set_lens(l0)
    return img, px


def objects(img, px, spec):
    """Particles of the wanted kind in a frame, the most convincing first."""
    if spec["look"] == "square":
        return search.squares(img, px, spec["sizes"])
    if spec["look"] == "rod":
        return search.rods(img, px, spec["sizes"], (200.0, 1600.0))
    return search.compact(img, px, spec["sizes"])


def recognise(img, px, pos, spec, size_nm, within_nm=10.0):
    """Position of the particle of about size_nm nearest to pos, None if there is none within within_nm."""
    n, h = img.shape[0], int(round(110.0 / px))
    i, j = (int(np.clip(round(p / px + (n - 1) / 2), h, n - h)) for p in (pos[1], pos[0]))
    cut = img[i - h:i + h, j - h:j + h]
    if spec["look"] == "square":
        found = search.squares(cut, px, [v for v in spec["sizes"] if 0.75 * size_nm < v < 1.3 * size_nm] or [size_nm])
        found = [q for q in found if q["contrast"] > 0.6 * found[0]["contrast"]]
    else:
        found = search.compact(cut, px, (0.7 * size_nm, 1.4 * size_nm))
    at = [np.array([q["x"] + (j - 0.5 - (n - 1) / 2) * px, q["y"] + (i - 0.5 - (n - 1) / 2) * px]) for q in found]
    at = [q for q in at if np.hypot(*(q - pos)) < within_nm]
    return min(at, key=lambda q: np.hypot(*(q - pos))) if at else None


def follow(S, expect_nm=(0.0, 0.0), within_nm=150.0):
    """Position (nm) of the target after a stage move that should shift the picture by expect_nm: the frame against the last one as a whole, then a window around the
    target alone, so that neighbours at another height or a bending film do not pull it away."""
    img0, pos0 = S.target
    img, px = picture(S)
    pos = pos0 + zone.frame_shift(img0, img, within_nm / px, np.asarray(expect_nm) / px) * px
    n, h = img.shape[0], int(round(70.0 / px))
    c0, c1 = (np.round((np.asarray(p) / px + (n - 1) / 2)).astype(int) for p in (pos0, pos))
    if all(h <= v < n - h for v in (*c0, *c1)):
        a, b = (f[c[1] - h:c[1] + h, c[0] - h:c[0] + h] for f, c in ((img0, c0), (img, c1)))
        fine = zone.frame_shift(a, b, 12.0 / px) * px + (c1 - c0) * px
        if np.hypot(*(pos0 + fine - pos)) < 10.0:
            pos = pos0 + fine
    if S.look is not None:                                 # where the particle itself is recognised, that is its place
        seen = recognise(img, px, pos, *S.look)
        if seen is not None:
            pos = seen
    S.target = (img, pos)
    return pos


def centre_rod(S, tol_nm=4.0, tries=8, within_nm=300.0):
    """Middle of a long rod to the frame centre, at 28.5 kx, where both ends are seen: at 94 kx nothing shows how far it has
    moved along itself."""
    rod = S.rod
    S.imaging()
    S.set_lens(0.0)
    S.set_mag(28500)
    S.set_exposure(S.wide_beam(0.58))
    last = moved = None
    for _ in range(tries):
        for under in (5e-6, 10e-6):
            img, px = picture(S, under)
            c = [q for q in search.rods(img, px, (0.4 * rod["size"], 2.5 * rod["size"]), (0.75 * rod["length"], 1.2 * rod["length"]))
                 if abs(math.sin(q["angle"] - rod["angle"])) < 0.15 and math.hypot(q["x"], q["y"]) < within_nm]
            if c:                                           # parallel neighbours exist: the same length, then the nearest
                c.sort(key=lambda q: 500.0 * abs(q["length"] / rod["length"] - 1) + math.hypot(q["x"], q["y"]))
                break
        else:
            np.savez(S.out / "rod_lost.npz", img=img, px=px, rod=[rod["size"], rod["length"], rod["angle"]])
            raise NextObject("the rod is not found again")
        off = np.array([c[0]["x"], c[0]["y"]]) - S.axis_28
        if moved is not None and np.hypot(*moved) > 40:       # the stage response as this move showed it
            S.J_stage = S.J_stage + 0.8 * np.outer(off - last - S.J_stage @ moved, moved) / (moved @ moved)
        if np.hypot(*off) < tol_nm:
            break
        last, moved = off, S.move_picture(-off)
    S.set_mag(94000)
    S.set_exposure(S.wide_beam(WIDE))
    return off


def centre(S, tol_nm=4.0, tries=6):
    """Target to the frame centre with the stage, at 94 kx with the wide beam. Raises NextObject if it leaves the field."""
    if S.rod is not None:
        return centre_rod(S)
    S.imaging()
    S.set_mag(94000)
    S.set_exposure(S.wide_beam(WIDE))
    off = follow(S)
    for _ in range(tries):
        if np.hypot(*off) < tol_nm:
            return off
        moved = S.move_picture(-off)
        new = follow(S, S.J_stage @ moved, 30.0 + 0.3 * np.hypot(*moved))
        if np.hypot(*moved) > 30:
            got = new - off
            if np.hypot(*(got + off)) < 0.6 * np.hypot(*off):
                S.J_stage = S.J_stage + 0.7 * np.outer(got - S.J_stage @ moved, moved) / (moved @ moved)
        off = new
    if np.hypot(*off) > 25.0:
        raise NextObject("the object could not be centred (%.0f nm away)" % np.hypot(*off))
    return off


def tilt_to(S, ab_deg):
    """Stage tilt; both axes always arrive from below, so that the backlash stays the same."""
    st = S.m.specimen.stage
    S.imaging()
    st.absolute_move(StagePosition(a=math.radians(ab_deg[0] - 0.3), b=math.radians(ab_deg[1] - 0.3)))
    st.absolute_move(StagePosition(a=math.radians(ab_deg[0]), b=math.radians(ab_deg[1])))
    S.n_moves += 2
    return np.degrees([st.position.a, st.position.b])         # what the goniometer reads afterwards (backlash)


def show_small_beam(S):
    """One short BM-Ceta frame of the small beam in imaging (it spreads over more than 1e4 native pixels: about 1e3 e/px/s).
    Without it the fluorescent screen of the twin still shows light of the last wide-beam frame in the next pattern, and
    the dose of the central disc is read far too low."""
    S.screen(False)
    S.m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.01)
    S.n_ceta += 1


def find_direct_beam(S):
    """Where the transmitted disc falls, from a pattern beside the particle (it stays there for the whole run)."""
    S.move_picture((70.0, 70.0))
    S.nano_beam()
    show_small_beam(S)
    P, _ = S.pattern()
    S.direct[S.cl] = zone.pattern_geometry(P)
    S.imaging()
    S.set_mag(28500)                                        # the small beam, centred at 94 kx, seen at the lower magnification
    S.axis_28 = S.spot()["c"]
    S.log("the centre of the 94 kx picture is at (%.0f, %.0f) nm in the 28.5 kx picture" % tuple(S.axis_28))
    S.move_picture((-70.0, -70.0))


def to_zone_axis(S, cr, spec, size_nm, hook, tol_mrad=1.0):
    """Pattern -> orientation -> tilt towards the nearest zone axis, until it is within tol_mrad of the beam. Raises
    NextObject if the first pattern is not one of this crystal, or if the fit breaks down later."""
    t_range = spec.get("t") or (spec["thick"][0] * size_nm, spec["thick"][1] * size_nm)
    p = S.m.specimen.stage.position
    ab, ps, fit, hist = np.degrees([p.a, p.b]), [], None, []
    cover = min(1.0, (size_nm if spec["look"] == "rod" else 0.8 * size_nm ** 2 / 28.0) / 28.0)      # beam of 18 nm radius
    poor, max_patterns, scan, guesses = 0, spec.get("patterns", 8), None, 0
    for it in range(max_patterns):
        centre(S)
        S.nano_beam()
        if S.rod is not None:
            show_small_beam(S)
        P, mpp = S.pattern()
        S.k_pattern = S.k_pattern + 1
        np.save(S.out / ("pattern_%02d.npy" % S.k_pattern), P.astype(np.float32))
        p = orient.Spots(P, mpp, S.lam_m * 1e9, ab, cover, S.direct.get(S.cl))
        if p.n_spots < 3:
            raise NextObject("no crystal here: %d spots" % p.n_spots)
        ps.append(p)
        fit = orient.next_fit(cr, ps, t_range, spec["shape"], fit, spec.get("lies"), spec.get("strict", True),
                              margin=spec.get("margin", 0.8))
        a, b, uvw, ang = orient.nearest_zone(cr, fit["R"], ab, FLAT[0] if spec.get("lies") is FLAT else None)
        if fit["sure"] and ang < 12.0 and not p.two_rows():
            fit["sure"] = False                             # said to be on a zone axis, but a single row of spots
        elif not fit["sure"] and ang < 30.0 and p.two_rows() and fit["scores"][-1] > (0.8 if S.rod else 0.85) and min(fit["scores"]) > 0.7:
            fit["sure"] = True                              # a pattern near an axis fits together with all the others
        S.log("pattern %d at alpha %.2f beta %.2f: %d spots, match %.3f, %s; %s is %.1f mrad away, t %.0f nm" % (
            it, ab[0], ab[1], p.n_spots, fit["scores"][-1], "sure" if fit["sure"] else "ambiguous", uvw, ang, fit["t"]))
        hook("pattern", S=S, fit=fit, ab=ab, uvw=uvw, ang=ang)
        hist.append((ab.tolist(), uvw, ang, fit["scores"][-1]))
        poor = poor + 1 if fit["scores"][-1] < MATCH else 0
        if poor and (it == 0 or poor == 2 or not fit["sure"]):
            raise NextObject("the pattern does not fit %s (match %.2f)" % (cr.name, fit["scores"][-1]))
        if fit["sure"] and ang > 230.0 and it < 3 and spec["look"] != "rod":
            raise NextObject("the nearest zone axis is far away (%.0f mrad)" % ang)
        if fit["sure"] and (ang < tol_mrad or (ang < 2.0 and it > 0 and hist[-2][2] < 2.5)):
            break                                           # finer steps than that are lost in the backlash
        if not fit["sure"] and it >= 4 and spec["look"] != "rod":
            raise NextObject("the orientation stays ambiguous")      # others are easier: do not insist
        if it == max_patterns - 1:
            if not fit["sure"]:
                raise NextObject("the orientation stays ambiguous")
            break
        if fit["sure"]:
            new = np.array([a, b])
        elif spec["look"] == "rod" and p.n_spots >= 10 and fit["scores"][-1] > 0.8 and ang < 60.0 and guesses < 4:
            guesses += 1                                    # more than one row of spots: a zone axis is near, try the best guess
            new = np.array([a, b])
        elif spec["look"] == "rod":                        # far from a zone only the row along the rod is seen: turn about the rod
            if scan is None:
                c = fit["R"][:2, 2] / np.hypot(*fit["R"][:2, 2])
                scan = [t * c for t in (2.5, 5.0, 7.5, 10.0, 12.5, 15.0, -2.5, -5.0, -7.5, -10.0, -12.5)]
            if not scan:
                raise NextObject("no zone axis within 15 degrees about the rod")
            new = scan.pop(0)
        else:
            new = np.array([a, b]) if it % 2 else ab + [1.5, 1.5]
        step = new - ab
        if scan is None or fit["sure"]:
            step = step * min(1.0, 7.0 / max(np.abs(step).max(), 1e-9))
        ab = ab + step
        ab = tilt_to(S, ab)
    return dict(tau=ang, uvw=uvw, tilt=ab, hist=hist)


def hrtem(S, sample, scherzer_nm, hook):
    """Scherzer defocus measured at 410 kx, images at 660 kx. The beam is condensed to a disc a little larger than the
    field and centred at 94 kx, where its edge is seen."""
    off = centre(S)
    S.log("particle %.1f nm from the centre before HRTEM" % np.hypot(*off))
    S.condense(150.0)
    S.measure_pivot(4e-3)
    S.set_mag(410000)
    S.set_exposure()
    S.focus_to(scherzer_nm)
    hook("focus", S=S)
    l0 = S.lens_m                                          # the stage drifted meanwhile
    off = centre(S)
    S.log("particle %.1f nm from the centre" % np.hypot(*off))
    hook("centred", S=S)
    S.set_lens(l0)
    S.condense(90.0)
    hook("centred", S=S)
    S.set_mag(660000)
    img, px = S.ceta(1024, check=True)
    path = S.out / ("%s_hrtem.npy" % sample)
    np.save(path, img.astype(np.float32))
    S.log("HRTEM image at 660 kx, pixel %.4f nm" % px)
    return [str(path)]


def back_to_centre(S):
    """The particle to the centre again, with the focus and the beam of the image. False if it is not found again."""
    l0, found = S.lens_m, True
    try:
        centre(S)
    except NextObject as why:
        S.log("not centred again after the image: %s" % why)
        found = False
    S.set_lens(l0)
    S.condense(90.0)
    S.set_mag(660000)
    return found


def image_again(S, sample, images):
    """Centre the particle again and take the image again. The stage drifts while the dose is checked on the fluorescent
    screen and during the first image, so that one is off centre. The beam, and so the exposure, is the same: no new check."""
    exposure = S.exposure
    if not back_to_centre(S):
        return images
    S.exposure = exposure
    img, px = S.ceta(1024, check=False)
    path = S.out / ("%s_hrtem_centred.npy" % sample)
    np.save(path, img.astype(np.float32))
    S.log("second HRTEM image, pixel %.4f nm" % px)
    return images + [str(path)]


def next_field(S, home, fields):
    """Stage to the next field of a spiral around home, about 1.7 um apart."""
    t = 2.0 * math.pi * 0.318 * math.sqrt(4 * (len(fields) + 1)) * 1.4
    r = 1.7e-6 * t / (2 * math.pi) + 0.5e-6
    fields.append((home[0] + r * math.cos(t), home[1] + r * math.sin(t)))
    S.m.specimen.stage.absolute_move(StagePosition(x=fields[-1][0], y=fields[-1][1]))
    S.n_moves += 1


def places(S, spec, tried):
    """28.5 kx frame 10 um under focus: spots worth a closer look (nm from the centre), the nearest convincing ones first,
    without those already visited (tried: stage positions in nm)."""
    S.imaging()
    S.set_lens(0.0)
    S.set_mag(28500)
    if S.m.optics.spot_size_index != 3:
        S.wide_beam(0.58)
    S.set_exposure(S.flood(0.58))
    S.set_lens(-10e-6)
    if spec.get("far"):
        S.set_lens(-5e-6)
    img, px = S.ceta(check=False)
    S.set_lens(0.0)
    here = np.array([S.m.specimen.stage.position.x, S.m.specimen.stage.position.y]) * 1e9
    ps = objects(img, px, spec) if spec.get("far") else S.particles(img, px, (6.0, 60.0))
    xy = np.array([[q["x"], q["y"]] for q in ps]).reshape(-1, 2)
    inv = np.linalg.inv(S.J_stage)
    lim = 0.40 * px * img.shape[0]
    ps = [q for q in ps if max(abs(q["x"]), abs(q["y"])) < lim
          and all(np.hypot(*(here - inv @ [q["x"], q["y"]] - t)) > 60.0 for t in tried)]
    if not ps:
        return [], img, px, here
    med = np.median([q["contrast"] for q in ps])

    def rank(q):
        d = np.sort(np.hypot(xy[:, 0] - q["x"], xy[:, 1] - q["y"]))
        crowded = len(d) > 1 and d[1] < spec.get("apart", 90.0)
        if spec["look"] == "rod":                           # thin rods first: their patterns are easier to read
            return (crowded, q["size"] > 25.0, math.hypot(q["x"], q["y"]))
        return (crowded, q["contrast"] < med, math.hypot(q["x"], q["y"]))
    return sorted(ps, key=rank), img, px, here


def run(microscope, sample, out_dir, hook=None, verbose=False):
    if sample not in SPECIMENS:
        raise NotImplementedError("no procedure for %s: nothing is exposed" % sample)
    spec = SPECIMENS[sample]
    m = microscope
    S = Scope(m, out_dir, verbose=verbose)
    hook = hook or (lambda tag, **kw: None)
    stage = m.specimen.stage
    scherzer_nm = -1.2 * math.sqrt(CS_M * S.lam_m) * 1e9
    cr = orient.Crystal(spec["crystal"], S.lam_m * 1e9, spec.get("shell"))

    # beam; zero tilt: a change of height then moves nothing sideways
    S.find_beam()
    stage.absolute_move(StagePosition(a=0.0, b=0.0))
    S.n_moves += 1
    # eucentric height at 28.5 kx: the 2 um field holds film edges and many particles, enough for the registration
    S.set_mag(28500)
    S.set_exposure(S.flood(0.58))
    home, fields = (stage.position.x, stage.position.y), []
    while True:
        try:
            S.eucentric()
            S.set_exposure(S.flood(0.58))
            S.align_rotation_centre()
            S.set_lens(-10e-6)
            S.calibrate_stage()
            S.set_lens(0.0)
            break
        except NoContrast as why:                           # bare film or a large hole: the next field
            S.log(str(why))
            if len(fields) == 10:
                raise
            next_field(S, home, fields)
            S.set_exposure(S.flood(0.58))
    hook("eucentric", S=S)

    tried, images, res, tested, left_behind = [], [], None, 0, []
    while not images and S.time() < TIME_LIMIT and len(fields) < 30:
        tilted = max(abs(stage.position.a), abs(stage.position.b)) > 1e-3
        if tilted:
            S.imaging()
            stage.absolute_move(StagePosition(a=0.0, b=0.0))
        todo, img, px, here = places(S, spec, tried)
        S.log("search: %d places not yet visited" % len(todo))
        if not todo:                                        # an empty field: go elsewhere
            next_field(S, home, fields)
            continue
        q = todo[0]
        S.set_lens(-10e-6)
        if spec["look"] == "rod":                           # few features in the field: the rod itself is followed
            S.rod = q
            try:
                centre_rod(S, within_nm=1200.0)
            except NextObject as why:
                S.log("object left: %s" % why)
                left_behind.append(str(why))
                tried.append(here - np.linalg.inv(S.J_stage) @ [q["x"], q["y"]])
                continue
        else:
            S.bring_to_centre((q["x"], q["y"]))
        S.set_lens(0.0)
        S.imaging()
        S.set_mag(94000)
        S.set_exposure(S.wide_beam(WIDE))
        img, px = picture(S)
        here = np.array([stage.position.x, stage.position.y]) * 1e9
        inv = np.linalg.inv(S.J_stage)
        tried.append(here)                                  # the place itself, whatever is found in it
        if spec["look"] == "rod":
            S.rod, found = q, [dict(q, x=0.0, y=0.0)]
        else:
            found = objects(img, px, spec)
        lim = 0.36 * px * img.shape[0]
        good = [o for o in found if max(abs(o["x"]), abs(o["y"])) < lim and o["contrast"] > 0.5 * found[0]["contrast"]
                and all(np.hypot(*(here - inv @ [o["x"], o["y"]] - t)) > 25.0 for t in tried[:-1])
                and not any(r is not o and r["contrast"] > 0.8 * o["contrast"]          # a neighbour would be in the beam too
                            and math.hypot(r["x"] - o["x"], r["y"] - o["y"]) < 18.0 + 0.6 * r["size"] for r in found)]
        if spec["look"] == "square":                        # thin cubes first: their patterns are easier to read
            good.sort(key=lambda o: max(o["size"], 25.0 if spec["sizes"][-1] > 20 else 0.0))
        S.log("94 kx: %d objects, %d worth a pattern %s" % (len(found), len(good), [(round(o["x"]), round(o["y"]), round(o["size"])) for o in good[:4]]))
        for o in good[:spec.get("per_field", 3)]:
            where = here - inv @ [o["x"], o["y"]]
            try:
                if S.i_nano is None:                        # tuning the small beam takes a minute, in which the stage drifts
                    S.nano_beam()
                    find_direct_beam(S)
                S.target = (img, np.array([o["x"], o["y"]]))
                S.look = None if spec["look"] == "rod" else (spec, o["size"])
                tested += 1
                hook("target", S=S, o=o)
                res = to_zone_axis(S, cr, spec, o["size"], hook)
                images = hrtem(S, sample, scherzer_nm, hook)
                images = image_again(S, sample, images)
                break
            except NextObject as why:
                S.log("object left: %s" % why)
                left_behind.append(str(why))
                tried.append(where)
                if max(abs(stage.position.a), abs(stage.position.b)) > 1e-3:
                    break                                   # tilted meanwhile: search again from the start
                if S.rod is not None:
                    break
                S.imaging()                                 # back to the frame in which the next one was seen
                img, px = S.target[0], px
                shift = S.target[1] - np.array([o["x"], o["y"]])
                for r in good:
                    r["x"], r["y"] = r["x"] + shift[0], r["y"] + shift[1]
    if not images:
        raise RuntimeError("no particle could be aligned (%d tested)" % tested)
    return {"images": images, "log": S.events, "zone_axis": res["uvw"], "left_mrad": res["tau"], "tilt_deg": res["tilt"].tolist(),
            "objects_tested": tested, "objects_left": left_behind, "history": res["hist"],
            "n_ceta": S.n_ceta, "n_flucam": S.n_flu, "n_stage_moves": S.n_moves}

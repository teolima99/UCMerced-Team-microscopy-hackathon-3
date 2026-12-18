"""Reader for Nanosurf WaveMode .nhf files of any image size and any number of points per curve (both file layouts, version 1.x and 2.x).
It offers the same interface as Map in ../c1_13_force_segmentation/forcelib/fio.py, so the code of 1.13, 1.14 and 1.15 runs on it unchanged:
curves are brought to 612 points per period (periodic cubic spline), the grid that code was written for."""
import os, sys, h5py, numpy as np
from scipy.interpolate import CubicSpline
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ('/c1_13_force_segmentation/forcelib', '/c1_15_contact_point', '/c1_14_force_reconstruction'): sys.path.insert(0, CH + p)
from fio import NPTS


class NotWaveMode(Exception):
    """the file cannot be analysed; the message says why"""


def resample(c):
    """curves (n, p) of one full period -> (n, 612): same phase axis, periodic cubic spline"""
    p = c.shape[1]
    if p == NPTS: return c
    e = min(8, p); t = np.arange(-e, p + e) / p; w = np.concatenate([c[:, -e:], c, c[:, :e]], 1).astype(np.float64)
    return CubicSpline(t, w, axis=1)(np.arange(NPTS) / NPTS).astype(np.float32)


def _num(a, *names, default=None):
    for n in names:
        if n in a:
            try: return float(a[n])
            except (TypeError, ValueError): return float(np.ravel(a[n])[0])
    if default is None: raise NotWaveMode('attribute missing: ' + names[0])
    return default


class AnyMap:
    """seg = 0 forward scan, 1 backward scan. Attributes: fw (free wave, counts, 612), nm_per_count, k (N/m), size_um, npix (lines), nx (pixels per line),
    nraw (points per curve in the file), freq (Hz), stored_a, stored_delay (s) and stored_phi (the same delay as a phase, degrees: the tip runs AHEAD of the stored free wave), topo (nm), attrs, complete (False if lines are missing)."""
    def __init__(self, path, seg=0):
        self.path = path
        try: self.h = h5py.File(path, 'r')
        except OSError as e: raise NotWaveMode('not a readable HDF5 file (%s)' % str(e)[:80])
        g = None
        for v in self.h.values():
            kind = str(v.attrs.get('group_type', v.attrs.get('measurement_type', v.attrs.get('measurement_mode', ''))))
            if isinstance(v, h5py.Group) and 'wavemode_nma' in kind: g = v; break
            if isinstance(v, h5py.Group): self.other = kind
        if g is None: raise NotWaveMode('no WaveMode nanomechanical map in the file (it holds: %s)' % (getattr(self, 'other', '') or 'unknown'))
        a = self.attrs = {k: v for k, v in g.attrs.items()}
        segs = sorted(k for k in g if isinstance(g[k], h5py.Group))
        if seg >= len(segs): raise NotWaveMode('scan direction %d is not in the file' % seg)
        s = g[segs[seg]]; ident = lambda d: str(d.attrs.get('signal_id', d.attrs.get('name', '')))
        pick = lambda grp, *ids: next((d for d in grp.values() if isinstance(d, h5py.Dataset) and ident(d) in ids and d.size), None)
        self.curves = pick(s, 'fast_in_deflection_16bit', 'NMA Deflection'); fw = pick(g, 'wavemode_free_wave', 'NMA Free Wave'); t = pick(s, 'Topography')
        if self.curves is None or fw is None: raise NotWaveMode('the map has no stored force curves' if self.curves is None else 'the map has no free wave')
        size = s.attrs.get('rect_axis_size'); self.nx, self.ny = (int(v) for v in np.ravel(size)) if size is not None else (int(a['image_points_per_line']), int(a['image_number_of_lines']))
        self.nraw = int(fw.size); done = self.curves.size // (self.nx * self.nraw); self.complete = done >= self.ny; self.npix = min(done, self.ny)
        if self.npix < 16 or self.nraw < 16: raise NotWaveMode('too little data: %d complete lines, %d points per curve' % (self.npix, self.nraw))
        self.k = _num(a, 'spm_probe_calibration_spring_constant'); self.sens = _num(a, 'spm_probe_calibration_deflection_sensitivity')
        if not (self.k > 0 and self.sens > 0): raise NotWaveMode('probe not calibrated (spring constant %g, sensitivity %g)' % (self.k, self.sens))
        ca = self.curves.attrs; vmax = float(ca.get('signal_calibration_max', ca.get('base_calibration_max', 5.0)))
        self.nm_per_count = vmax / 32767 * self.sens * 1e9; self.freq = _num(a, 'wavemode_frequency', 'wave_frequency', default=np.nan)
        rng = a.get('rect_axis_range'); self.size_um = (float(np.ravel(rng)[0]) if rng is not None and not isinstance(rng, (str, bytes)) else _num(a, 'image_size_x')) * 1e6
        self.fw = resample(fw[:].astype(np.float64)[None])[0].astype(np.float64); self.name = os.path.basename(path)
        self.stored_a = _num(a, 'wavemode_free_wave_amplitude_correction', default=np.nan); self.stored_delay = _num(a, 'wavemode_free_wave_phase_delay', default=np.nan)
        self.stored_phi = -self.stored_delay * self.freq * 360 if self.stored_delay else self.stored_delay     # s -> degrees of the period in the convention of calib.py: the free wave is moved EARLIER by the delay (confirmed by Nanosurf; sign_check.py shows the same on the stiffest pixels)
        self.topo = None
        if t is not None and t.size >= self.npix * self.nx:
            v = t[:self.npix * self.nx].astype(np.float64).reshape(self.npix, self.nx)
            if t.dtype.kind == 'i': v = v / 2 ** 31 * float(t.attrs.get('base_calibration_max', t.attrs.get('signal_calibration_max', 1)))
            self.topo = v * 1e9

    def rows(self, r0, r1):
        """curves of image lines r0..r1 -> (r1-r0, nx, 612), counts"""
        n = self.nx * self.nraw; c = self.curves[r0 * n:r1 * n]
        return resample(c.reshape(-1, self.nraw)).reshape(r1 - r0, self.nx, NPTS)


def write_nhf(path, curves, fw, size_um, k, sens, freq=4900.0, topo=None, stored=(1.0, 0.0), probe='simulated', k_nominal=0.4):
    """a minimal WaveMode file (layout 2.x) from curves in nm: {0: forward (ny, nx, p), 1: backward} and a free wave in nm (p points). Used by the dry run."""
    cnt = 5.0 / 32767 * sens * 1e9; q = lambda v: np.clip(np.round(v / cnt), -32767, 32767).astype(np.int16)
    with h5py.File(path, 'w') as h:
        h.attrs['nsf_file_version_major'] = 2; g = h.create_group('group_0000'); ny, nx, _ = curves[0].shape
        for n, v in dict(group_type='wavemode_nma', rect_axis_range=np.array([size_um, size_um]) * 1e-6, wavemode_frequency=freq, spm_probe_calibration_spring_constant=k, spm_probe_calibration_deflection_sensitivity=sens,
                         wavemode_free_wave_amplitude_correction=stored[0], wavemode_free_wave_phase_delay=stored[1], spm_probe_uuid=probe, spm_probe_model_name=probe, spm_probe_nominal_spring_constant=k_nominal).items(): g.attrs[n] = v
        g.create_dataset('dataset_0000', data=q(fw)).attrs['signal_id'] = 'wavemode_free_wave'
        for sg, c in curves.items():
            s = g.create_group('subgroup_%04d' % sg); s.attrs['rect_axis_size'] = np.array([nx, ny])
            d = s.create_dataset('dataset_0018', data=q(c).ravel()); d.attrs['signal_id'] = 'fast_in_deflection_16bit'; d.attrs['signal_calibration_max'] = 5.0
            if topo is not None: s.create_dataset('dataset_0022', data=topo.ravel() * 1e-9).attrs['signal_id'] = 'Topography'

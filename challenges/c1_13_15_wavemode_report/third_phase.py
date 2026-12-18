"""Is there a second soft phase inside the soft part of a map? In SBS-PS blends a third phase, a second kind of SBS, is sometimes seen (Gunstheimer 2025: two soft phases
at 46 and 91 MPa; Nanosurf confirmed that two phases are expected in these maps and that a third one sometimes appears). The rule was written before the result was seen (Dec 17):
a second soft phase is reported only if, inside the soft part and more than 5 pixels away from the stiff areas (at their border the tip feels both materials),
  1. the split of the soft part passes the SAME four tests and limits that regions.py uses for "two materials" (gap, separation, backward scan, no scan bands, adhesion), and
  2. the histogram of the slope of the soft part has two peaks (smoothed histogram, second peak at least 10 % of the first).
Otherwise the answer stays "not resolved by these data". Nothing is tuned here.
Added after the first run, because the soft part of the 18 kHz map has a texture only a few pixels wide and the two scans are displaced: the backward scan is first moved
by the whole-pixel displacement (up to 8 pixels along the line, 3 across) that makes its slope map most like the forward one. This can only help the second phase.
Usage: python third_phase.py FILE.nhf [...] [--png third_phase.png]   (1-2 minutes per map)"""
import argparse, numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from sklearn.mixture import GaussianMixture
import json, os, warnings; warnings.filterwarnings('ignore', category=RuntimeWarning)
from reader import AnyMap, NPTS
import feat, calib, regions
np.seterr(all='ignore'); ARI = regions.ARI; PROBES = json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/models/probes.json')); median3 = lambda v: ndi.median_filter(regions.fill(v), 3)


def extract(path, seg, cal):
    """slope and adhesion maps of one scan, as in report.py"""
    m = AnyMap(path, seg); A = {}
    for r in range(0, m.npix, 16):
        n = min(16, m.npix - r); F = feat.features(m.rows(r, r + n).reshape(-1, NPTS), m, cal)
        for k in ('slope', 'adh0'): A.setdefault(k, []).append(F[k].reshape(n, m.nx))
    return {k: np.concatenate(v).astype(np.float32) for k, v in A.items()}


def peaks(v, nb=120):
    """number of peaks of the smoothed histogram (1st-99th percentile) with a prominence of at least 10 % of the highest; and their places"""
    h, e = np.histogram(v, nb, range=tuple(np.percentile(v, [1, 99]))); h = ndi.gaussian_filter1d(h.astype(float), 3); p, _ = find_peaks(np.r_[0, h, 0], prominence=0.1 * h.max()); c = (e[1:] + e[:-1]) / 2
    return len(p), [float(c[i - 1]) for i in p]


def displacement(s, sb, mask, nx=8, ny=3):
    """whole-pixel displacement (dy, dx) of the backward slope map that gives the highest correlation with the forward one inside mask; and that correlation"""
    best = (-2, 0, 0); m = mask.copy(); m[:ny + 1] = m[-ny - 1:] = False; m[:, :nx + 1] = m[:, -nx - 1:] = False
    for dy in range(-ny, ny + 1):
        for dx in range(-nx, nx + 1): best = max(best, (float(np.corrcoef(s[m], np.roll(sb, (dy, dx), (0, 1))[m])[0, 1]), dy, dx))
    return best[1], best[2], best[0]


def inside(s, sb, adh, mask, quantity='slope'):
    """the tests of regions.split, on the pixels of mask only"""
    v = s[mask]; th = regions.otsu(v); hi, lo = mask & (s > th), mask & (s <= th); a, b = s[hi], s[lo]; gap = float(np.median(a) - np.median(b)); sep = gap / np.sqrt((regions.mad(a) ** 2 + regions.mad(b) ** 2) / 2)
    rep = float(ARI(hi[mask], (sb > th)[mask])); rolled = float(ARI(hi[mask], np.roll(sb > th, (40, 40), (0, 1))[mask]))
    c = np.where(mask, hi.astype(float), np.nan); tot = np.nanvar(c) + 1e-12; rows = np.nanmean(c, 1, keepdims=True) + 0 * c; cols = np.nanmean(c, 0, keepdims=True) + 0 * c
    band = [float(np.nanvar(np.where(mask, q, np.nan)) / tot) for q in (rows, cols)]
    A, B = regions.boot_median(adh, hi), regions.boot_median(adh, lo); n, where = peaks(v)
    g = GaussianMixture(2, n_init=3, random_state=0).fit(v[::max(1, len(v) // 30000), None]); mu = g.means_.ravel(); sd = np.sqrt(g.covariances_.ravel()); D = float(abs(mu[0] - mu[1]) / np.sqrt((sd ** 2).sum() / 2))
    t = dict(quantity=quantity, pixels=int(mask.sum()), threshold=th, upper_share=float(hi.sum() / mask.sum()), gap=gap, separation=float(sep), repeat=rep, repeat_shifted=rolled, line=band[0], column=band[1], adhesion_upper=A, adhesion_lower=B,
             adhesion_differs=bool(A[1] > B[2] or B[1] > A[2]), peaks=n, peak_places=where, mixture_means=[float(q) for q in np.sort(mu)], mixture_distance=D, mixture_small_weight=float(g.weights_.min()))
    L = regions.LIMITS; t['passes'] = bool(gap >= L['gap'] and sep >= L['separation'] and rep >= L['repeat'] and max(band) <= L['bands'] and t['adhesion_differs'] and n >= 2)
    return t, hi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--png'); a = ap.parse_args(); shown = []
    for path in a.files:
        m = AnyMap(path); p = PROBES.get(str(m.attrs.get('spm_probe_uuid', ''))); stored = np.isfinite(m.stored_a) and not (m.stored_a == 1 and m.stored_delay == 0)
        if stored: cal = dict(a=m.stored_a, phi=m.stored_phi)
        elif p: cal = dict(a=p['a'], phi=p['phi'])
        else: e = calib.estimate(m, feat); cal = dict(a=e['a'], phi=e['phi'])
        F, B = extract(path, 0, cal), extract(path, 1, cal); adh = F['adh0'] * m.k; S = regions.split(F['slope'], adh, B['slope']); stiff = S['stiff']; s, sb = median3(F['slope']), median3(B['slope'])
        far = ndi.distance_transform_edt(~stiff) > 5; dy, dx, cc = displacement(s, sb, far); c0 = float(np.corrcoef(s[far], sb[far])[0, 1]); sb = np.roll(sb, (dy, dx), (0, 1))
        print('%s  (%d x %d pixels, %.1f um)\n  first split: two %s, stiff %.1f %%, threshold %.3f | soft pixels %d, of them more than 5 pixels from a stiff area %d (%.0f %%)'
                                                             % (m.name, m.npix, m.nx, m.size_um, S['two'], 100 * S['share'], S['threshold'], (~stiff).sum(), far.sum(), 100 * far.sum() / max(1, (~stiff).sum())), flush=True)
        print('  backward scan moved by %d pixels along the line and %d across: correlation of the slope inside the soft part, away from stiff areas, %.2f (not moved: %.2f)' % (dx, dy, cc, c0), flush=True)
        for label, mask in (('soft part, away from stiff areas', far), ('soft part, all of it', ~stiff), ('stiff part (for comparison)', stiff)):
            for q, (x, xb) in (('slope', (s, sb)), ('log10 contact stiffness', tuple(np.log10(np.clip(m.k * np.clip(v, 0.02, 0.98) / (1 - np.clip(v, 0.02, 0.98)), 1e-3, None)) for v in (s, sb)))):
                if q != 'slope' and label.startswith('stiff'): continue
                t, hi = inside(x, xb, adh, mask, q)
                print('  %-33s %-24s peaks %d at %s | split at %.3f, upper share %.0f %%, gap %.3f (limit 0.10 for the slope), separation %.1f widths (limit 3), backward scan ARI %.2f (limit 0.5; shifted %.2f), bands %.0f / %.0f %% (limit 60), '
                      'adhesion upper %.2f (%.2f-%.2f) lower %.2f (%.2f-%.2f) nN | mixture of two: means %s, distance %.1f widths, smaller weight %.2f | RULE PASSED: %s'
                      % (label, q, t['peaks'], np.round(t['peak_places'], 3).tolist(), t['threshold'], 100 * t['upper_share'], t['gap'], t['separation'], t['repeat'], t['repeat_shifted'], 100 * t['line'], 100 * t['column'], *t['adhesion_upper'], *t['adhesion_lower'],
                         np.round(t['mixture_means'], 3).tolist(), t['mixture_distance'], t['mixture_small_weight'], t['passes'] if q == 'slope' else 'not judged (the limits are for the slope)'), flush=True)
                if label.startswith('soft part, away') and q == 'slope': shown.append((m, s, stiff, far, hi, t, adh))
    if a.png and shown:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(shown), 4, figsize=(19, 4.6 * len(shown)), squeeze=False)
        for r, (m, s, stiff, far, hi, t, adh) in enumerate(shown):
            ext = (0, m.size_um, 0, m.size_um * m.npix / m.nx); lo_, hi_ = np.percentile(s[~stiff], [1, 99])
            h = ax[r, 0].imshow(s, extent=ext, origin='lower', cmap='viridis', interpolation='nearest'); plt.colorbar(h, ax=ax[r, 0], fraction=.046); ax[r, 0].set_title('%s\nin-contact slope (1 = rigid)' % ('%.0f kHz' % (m.freq / 1e3)))
            h = ax[r, 1].imshow(np.where(stiff, np.nan, s), extent=ext, origin='lower', cmap='magma', vmin=lo_, vmax=hi_, interpolation='nearest'); plt.colorbar(h, ax=ax[r, 1], fraction=.046); ax[r, 1].set_title('soft part only, own colour scale\n(stiff part white)')
            c = np.where(stiff, np.nan, np.where(far, np.where(hi, 2., 1.), 0.)); h = ax[r, 2].imshow(c, extent=ext, origin='lower', cmap='cividis', interpolation='nearest'); ax[r, 2].set_title('soft part cut in two at %.2f\n(dark: border of a stiff area, not judged)' % t['threshold'])
            ax[r, 3].hist(s[far], 120, range=(lo_, hi_), color='0.35', label='soft, away from stiff areas'); ax[r, 3].hist(s[~stiff & ~far], 120, range=(lo_, hi_), color='C1', alpha=.6, label='soft, at the border'); ax[r, 3].axvline(t['threshold'], color='r', ls='--')
            ax[r, 3].set_xlabel('in-contact slope'); ax[r, 3].set_ylabel('pixels'); ax[r, 3].legend(fontsize=8); ax[r, 3].set_title('peaks: %d, backward scan agrees %.2f (ARI)\nsecond soft phase: %s' % (t['peaks'], t['repeat'], 'yes' if t['passes'] else 'not resolved'))
            for q in ax[r, :3]: q.set_xlabel('um')
        fig.suptitle('Is there a second soft phase inside the soft part? Data: Nanosurf', y=1.0); fig.tight_layout(); fig.savefig(a.png, dpi=110)


if __name__ == '__main__': main()

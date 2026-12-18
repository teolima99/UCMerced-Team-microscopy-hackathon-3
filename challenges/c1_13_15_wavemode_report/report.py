"""One command from raw Nanosurf WaveMode files (.nhf) to a short report per file: maps, regions, numbers with uncertainty, and warnings where the data
do not support a claim.   python report.py FILE_OR_FOLDER [...] --out reports
Writes <out>/index.html (all files), and for each file <name>.html and <name>.json. Files that cannot be analysed are listed with the reason."""
import argparse, base64, glob, html, io, json, os, sys, time, traceback, warnings, numpy as np
from scipy import ndimage as ndi
from reader import AnyMap, NotWaveMode, NPTS
import feat, calib, objects, regions, run_recon
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(os.path.join(os.path.dirname(HERE), 'c1_15_joint_contact_point')); import contact_map; warnings.filterwarnings('ignore', category=RuntimeWarning)
PROBES = json.load(open(HERE + '/models/probes.json')); FORCE_SCATTER = 0.034     # scatter of k x sensitivity over seven recalibrations of one probe
MAPS = ('slope', 'adh0', 'peak0', 'diss_cal', 'kstor', 'rms_h', 'inwin', 'narrow', 'wide')


def reference(path):
    """height calibration from a map on a hard sample (sapphire, silicon) with the same probe and laser position: every pixel is rigid"""
    e = calib.estimate(AnyMap(path), feat, step=2); return dict(a=e['rho_median'], phi=e['phi_median'])


def calibration(m, W, ref=None):
    """amplitude factor a and phase of the free wave: stored in the file, known for this probe, or estimated on the stiffest pixels (in this order of trust).
    Returns calibration, relative uncertainty of a, and how it was found."""
    est = calib.estimate(m, feat, step=max(1, m.npix // 128)); own = est['plateau'] >= 0.05; known = PROBES.get(str(m.attrs.get('spm_probe_uuid', '')))
    info = dict(estimate=est, stored=[m.stored_a, m.stored_phi])
    if ref is not None: return ref, 0.02, dict(info, source='map on a hard reference sample')
    if np.isfinite(m.stored_a) and np.isfinite(m.stored_phi) and not (m.stored_a == 1 and m.stored_delay == 0):
        W.append(('caution', 'The height calibration stored in the file is used (factor %.3f, delay %.2f us = %.2f degrees of the period). The stiffest pixels of this map give factor %.3f and %.2f degrees. The delay is in seconds and moves the free wave earlier (confirmed by Nanosurf).' % (m.stored_a, m.stored_delay * 1e6, -m.stored_phi, est['a'], -est['phi'])))
        return dict(a=m.stored_a, phi=m.stored_phi), 0.02, dict(info, source='stored in the file')
    W.append(('caution', 'The file does not hold a measured height calibration (amplitude factor and phase are missing or at their defaults 1 and 0).'))
    if known and own and abs(est['a'] / known['a'] - 1) < 0.05: return dict(a=est['a'], phi=est['phi']), 0.03, dict(info, source='stiffest areas of this map, consistent with the other maps of this probe')
    if known: return dict(a=known['a'], phi=known['phi']), 0.03, dict(info, source='other maps of the same probe (models/probes.json)')
    W.append(('not supported', 'Absolute stiffness: the probe is unknown, so the stiffest pixels (%.0f %% of the map) are ASSUMED rigid. If they are not, every slope and stiffness here is too high. The ranking of the regions is not affected.' % (100 * est['plateau'])))
    return dict(a=est['a'], phi=est['phi']), 0.10, dict(info, source='stiffest pixels of this map, assumed rigid')


def extract(path, seg, cal):
    m = AnyMap(path, seg); A = {}
    for r in range(0, m.npix, 16):
        n = min(16, m.npix - r); F = feat.features(m.rows(r, r + n).reshape(-1, NPTS), m, cal)
        F['narrow'], F['wide'] = (calib.harmonic(feat.to_x(m.rows(r, r + n).reshape(-1, NPTS), m)[1], m.fw * m.nm_per_count, w)[0] / cal['a'] for w in ((280, 330), (230, 380)))
        for k in MAPS: A.setdefault(k, []).append(F[k].reshape(n, m.nx))
    return {k: np.concatenate(v).astype(np.float32) for k, v in A.items()}


def contact(m, cal, W, grid=48):
    """first touch (the gap closes) on grid x grid pixels by the joint network of 1.15, with its own rule for refusing a curve"""
    C = contact_map.curves(m, cal, grid); W += [('caution', 'Contact point: ' + n + '.') for n in C['notes']]
    try: T = contact_map.touch(C, *contact_map.load())
    except ValueError as e: W.append(('not supported', 'Contact point: %s.' % e)); return None
    return dict(C=C, T=T, shape=(len(C['iy']), len(C['ix'])), refused=float(T['refused'].mean()))


def contact_numbers(K, cls, W):
    """refusals and typical depth after first touch, region by region. Where more than half of the curves are refused no number is given: the rest are the easy curves, not typical ones"""
    T = K['T']; no = T['refused']; out = dict(refused=K['refused'], pixels=list(K['shape']), regions={})
    for c, mask in cls.items():
        g = mask[np.ix_(K['C']['iy'], K['C']['ix'])].ravel()
        if g.sum() < 10: continue
        r = out['regions'][c] = dict(curves=int(g.sum()), refused=float(no[g].mean())); ok = g & ~no
        if r['refused'] <= 0.5: r.update(first_touch=float(np.median(T['first_touch'][ok])), depth_nm=float(np.median(T['depth_nm'][ok])), depth_spread=[float(v) for v in np.percentile(T['depth_nm'][ok], [25, 75])], expected_error_samples=float(np.median(T['touch_sigma'][ok])))
        else: W.append(('not supported', 'Contact point of the %s region: the network refuses %.0f %% of its curves. The kept ones are shown in the map, but no number is given for the region.' % (c, 100 * r['refused'])))
    if 0.1 < K['refused'] <= 0.5 or any(0.1 < r['refused'] <= 0.5 for r in out['regions'].values()): W.append(('caution', 'Contact point: the network refuses %.0f %% of the curves (orange in the map).' % (100 * K['refused'])))
    return out


REGIONS = (*objects.NAMES, 'other stiff spots'); COLOURS = ('#3b6fb6', '#d9d9d9', '#d7301f', '#f2b632', '#f4a582')          # matrix, large stiff areas, discs, fibres, rest of the threshold


def small_objects(m, F, adh, S, W):
    """regions seen against the matrix beside them: large stiff areas, discs, fibres, matrix (objects.py). Regions are not materials: a disc and a large area can be the same polymer"""
    O = objects.find(F['slope'], S['threshold'], m.topo); cut, gap, kind = O['contrast_cut'], S['tests']['gap'], O['kind']; s = regions.fill(F['slope']); usable = cut < gap
    if not usable: W.append(('not supported', 'Small discs and fibres: the soft matrix itself varies so much that an object must stand %.2f above it to be seen, and the whole step from soft to stiff is %.2f. None are counted.' % (cut, gap)))
    elif cut > gap / 2: W.append(('caution', 'Small discs: the soft matrix is uneven, so only those %.2f stiffer than it are outlined as discs, against a step of %.2f from soft to stiff. Many small ones are missed; some of them show as "other stiff spots".' % (cut, gap)))
    else: W.append(('caution', 'Small discs: in a count by eye on other maps about one in five was missed, mostly discs 3-4 pixels wide.'))
    # do the two rules agree? Separate stiff pieces (global threshold, 4 pixels or more) that touch no outlined disc, large area or fibre. If they are more than the discs, the number of discs is withheld.
    # Written after the SBS-PS maps were seen: it decides only whether a number is printed, it changes no outline.
    lab, n = ndi.label(S['stiff'] & (kind != 1), np.ones((3, 3))); near = ndi.binary_dilation((kind == 1) | (kind == 2), iterations=3) | ndi.binary_dilation(kind == 3); ids = np.arange(1, n + 1)
    left = int(((ndi.sum(lab > 0, lab, ids) >= 4) & (ndi.maximum(near, lab, ids) == 0)).sum()) if n else 0; agree = left <= len(O['discs'])
    if usable and not agree: W.append(('not supported', 'A number of discs: %d are outlined, but the threshold of the whole map marks %d more separate stiff spots. The two rules disagree, so the outlined discs are only some of the small objects.' % (len(O['discs']), left)))
    if not usable: kind = np.where(kind == 1, 1, 0).astype(np.uint8)
    kind = np.where((kind == 0) & S['stiff'], 4, kind).astype(np.uint8)          # above the threshold of the whole map, but not outlined as a disc: kept visible, because in the SBS-PS maps the threshold finds more small spots
    return dict(kind=kind, usable=usable, cut=cut, count_supported=bool(usable and agree), spots_not_outlined=left, discs=len(O['discs']) if usable else None, diameter_nm=float(np.median([2 * d['radius'] for d in O['discs']]) * m.size_um * 1e3 / m.nx) if usable and O['discs'] else None,
                regions={n: dict(share=float((kind == i).mean()), slope=float(np.median(s[kind == i])), adhesion_nN=float(np.median(adh[kind == i]))) for i, n in enumerate(REGIONS) if (kind == i).sum() >= 20})


def thinning(m, cal, th, s=8, lines=16):
    """would one point in s have given the same map? Low-pass filter first, then a cubic spline through the kept points, as in 1.14; 'drop' = without the filter, for comparison"""
    if m.nraw != NPTS: return None
    R = np.concatenate([m.rows(r, r + 1)[0] for r in np.linspace(0, m.npix - 1, lines).astype(int)])[::2]; x = feat.to_x(R, m)[1]; q0 = run_recon.quantities(x, m, cal); out = dict(step=s)
    for acq in ('drop', 'filter'):
        q = run_recon.quantities(run_recon.interp(run_recon.record(x, s, acq), run_recon.known(s), 'cubic'), m, cal)
        out[acq] = dict(same_region=float(((q['slope'] > th) == (q0['slope'] > th)).mean()), adhesion_nN=float(np.median(np.abs(q['adhesion_nN'] - q0['adhesion_nN']))))
    return out


def analyse(path, name=None, ref=None):
    t0 = time.time(); m = AnyMap(path); W = []; name = name or os.path.splitext(os.path.basename(path))[0]
    if not m.complete: W.append(('caution', 'The map is incomplete: %d of %d lines.' % (m.npix, m.ny)))
    if m.nraw != NPTS: W.append(('caution', 'The file has %d points per curve; they are interpolated to the 612 this code was written for.' % m.nraw))
    turn = int(np.argmin(m.fw))
    if abs(turn - NPTS / 2) > 12: W.append(('not supported', 'The free wave turns at %.0f %% of the period instead of 50 %%: the fixed windows of this code do not fit this file.' % (100 * turn / NPTS)))
    clip = float((np.abs(m.rows(m.npix // 2, m.npix // 2 + 1)) > 32600).mean())
    if clip > 0.001: W.append(('not supported', 'The deflection signal is saturated in %.1f %% of the samples.' % (100 * clip)))
    cal, da, info = calibration(m, W, ref); F = extract(path, 0, cal)
    try: B = extract(path, 1, cal)
    except NotWaveMode: B = None; W.append(('caution', 'No backward scan: repeatability cannot be checked.'))
    adh = F['adh0'] * m.k; S = regions.split(F['slope'], adh, None if B is None else B['slope']); stiff = S['stiff']; T = S['tests']
    if S['two']:
        verdict = 'At least two materials: a stiff one on %.1f %% of the map and a soft one.' % (100 * S['share'])
        W.append(('caution', 'The count is a lower limit: this test separates stiff from soft. Two materials of equal stiffness count as one.'))
        if S['share'] < 0.1 or S['share'] > 0.9: W.append(('caution', 'One material covers only %.1f %% of the map. In such maps automatic clustering (1.13) splits the matrix and misses the rare material; only the slope threshold finds it.' % (100 * min(S['share'], 1 - S['share']))))
        T['windows'] = [float(regions.ARI((median3(F[k]) > regions.otsu(median3(F[k]))).ravel(), stiff.ravel())) for k in ('narrow', 'wide')]
        if min(T['windows']) < 0.5: W.append(('caution', 'The outline of the regions depends on the part of the curve used for the slope: with a shorter or longer fit window the automatic threshold gives other regions (agreement %.2f and %.2f).' % tuple(T['windows'])))
        cls = dict(soft=~stiff, stiff=stiff)
    else:
        verdict = 'One material, or a second one that these data do not resolve.'; W.append(('not supported', 'A count of two materials: ' + '; '.join(S['why']) + '.')); cls = dict(all=np.ones_like(stiff))
    rows = []
    for nm_, key, unit, scale, sysf in (('In-contact slope (1 = rigid)', 'slope', '', 1.0, 'a'), ('Adhesion', 'adh0', 'nN', m.k, 'f'), ('Peak force', 'peak0', 'nN', m.k, 'f'), ('Energy lost per cycle', 'diss_cal', 'aJ', 1.0, 'af')):
        for c, mask in cls.items():
            v, lo, hi = regions.boot_median(F[key] * scale, mask); d = 0.0 if B is None else abs(float(np.nanmedian(B[key][mask] * scale)) - v) / 2; s = abs(v) * np.hypot(da if 'a' in sysf else 0, FORCE_SCATTER if 'f' in sysf else 0)
            rows.append(dict(quantity=nm_, region=c, unit=unit, value=v, pm=float(np.sqrt(((hi - lo) / 2) ** 2 + d ** 2 + s ** 2)), place=(hi - lo) / 2, direction=d, calibration=float(s)))
    soft = adh if not S['two'] else np.where(stiff, np.nan, adh); line = np.nanmedian(soft, 1); bands = float(np.nanvar(line) / np.nanvar(np.clip(soft, *np.nanpercentile(soft, [1, 99]))))
    if bands > 0.5:
        msg = 'Adhesion as a property of the material: %.0f %% of its variation inside one region follows the scan lines (bands). The tip or the baseline changed during the scan.' % (100 * bands)
        if S['two']:
            pair = [np.median(adh[i][~stiff[i]]) - np.median(adh[i][stiff[i]]) for i in range(m.npix) if 5 < stiff[i].sum() < m.nx - 5]
            if len(pair) > 10: T['adhesion_same_line'] = float(np.median(pair)); msg += ' Compared inside the same lines, the soft region is %.1f nN %s adhesive than the stiff one.' % (abs(T['adhesion_same_line']), 'more' if T['adhesion_same_line'] > 0 else 'less')
        W.append(('not supported', msg))
    neg = [q['region'] for q in rows if q['quantity'].startswith('Energy') and q['value'] < 0]
    if neg: W.append(('not supported', 'Energy lost per cycle of the %s region: it comes out negative, which is impossible. The phase of the free wave is not known well enough in this file.' % ' and '.join(neg)))
    for c, mask in cls.items():          # contact stiffness k r / (1 - r): only where the slope is clearly below 1
        r = float(np.nanmedian(F['slope'][mask])); e = r * da
        if r + 2 * e < 0.95: rows.append(dict(quantity='Contact stiffness', region=c, unit='N/m', value=m.k * r / (1 - r), pm=m.k * e / (1 - r) ** 2, place=0.0, direction=0.0, calibration=m.k * e / (1 - r) ** 2))
        else: W.append(('not supported', 'Stiffness of the %s region: its slope (%.2f) cannot be told from a rigid sample with this cantilever.' % (c, r)))
    lim = [float((median3(F['slope']) > S['threshold'] + q * T['gap'] / 2).mean()) for q in (0.5, -0.5)] if T else [np.nan, np.nan]
    if F['rms_h'].size and np.nanmedian(F['rms_h']) > 3 * np.nanmedian(feat.hf_noise(feat.to_x(m.rows(0, 1)[0], m)[1])) + 1: W.append(('caution', 'The in-contact part of the curves is not well described by a linear contact.'))
    N = small_objects(m, F, adh, S, W) if S['two'] and m.topo is not None else None; K = contact(m, cal, W); H = thinning(m, cal, S['threshold'])
    Q = None if K is None else contact_numbers(K, cls, W)
    R = dict(file=os.path.basename(path), name=name, size_um=m.size_um, pixels=[m.npix, m.nx], points=m.nraw, frequency_Hz=m.freq, k=m.k, probe=str(m.attrs.get('spm_probe_model_name', '')), verdict=verdict, two=S['two'], share=S['share'], share_range=lim, threshold=S['threshold'], tests=T,
             calibration=dict(a=cal['a'], phi=cal['phi'], rel=da, source=info['source'], stiffest=info['estimate']['a'], plateau=info['estimate']['plateau']), rows=rows, contact=Q, thinning=H, regions=None if N is None else {k: v for k, v in N.items() if k != 'kind'}, warnings=W, seconds=time.time() - t0)
    return R, figure(m, F, adh, S, K, cal, cls, N)


def median3(v):
    from scipy.ndimage import median_filter; return median_filter(regions.fill(v), 3)


def figure(m, F, adh, S, K, cal, cls, N=None):
    um = m.size_um; ext = (0, um, 0, um * m.npix / m.ny); st = S['stiff']; fig, ax = plt.subplots(2, 4, figsize=(17, 8)); ax = ax.ravel(); P = lambda v: dict(vmin=np.nanpercentile(v, 1), vmax=np.nanpercentile(v, 99))
    def im(a, v, t, lab, **kw): h = a.imshow(v, extent=ext, origin='lower', interpolation='nearest', **kw); plt.colorbar(h, ax=a, fraction=.046).set_label(lab); a.set_title(t); a.set_xlabel('x (um)'); a.set_ylabel('y (um)')
    if m.topo is not None: v = m.topo - np.median(m.topo, 1, keepdims=True); im(ax[0], v, 'Topography (line median removed)', 'nm', cmap='gray', **P(v))
    else: ax[0].text(.5, .5, 'no topography in the file', ha='center'); ax[0].axis('off')
    im(ax[1], F['slope'], 'In-contact slope', '1 = rigid', **P(F['slope'])); im(ax[2], adh, 'Adhesion', 'nN', **P(adh))
    if N is not None:
        ax[3].imshow(N['kind'], extent=ext, origin='lower', cmap=ListedColormap(COLOURS), interpolation='nearest', vmin=-.5, vmax=4.5); ax[3].set_title('Regions'); ax[3].set_xlabel('x (um)'); ax[3].set_ylabel('y (um)')
        ax[3].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COLOURS[i], ec='0.5', label='%s %.1f %%' % (n if n != 'discs' else '%d discs' % N['discs'] if N['count_supported'] else 'some of the discs', 100 * N['regions'][n]['share'])) for i, n in enumerate(REGIONS) if n in N['regions']], fontsize=7, loc='upper right', framealpha=.9)
    elif S['two']: ax[3].imshow(st, extent=ext, origin='lower', cmap=ListedColormap(['C0', 'C3']), interpolation='nearest', vmin=0, vmax=1); ax[3].set_title('Regions: stiff (red) %.1f %%, soft (blue)' % (100 * st.mean())); ax[3].set_xlabel('x (um)'); ax[3].set_ylabel('y (um)')
    else: ax[3].text(.5, .5, 'No second material supported:\n' + '\n'.join(S['why']), ha='center', va='center', wrap=True, fontsize=9); ax[3].axis('off')
    v = F['slope'][np.isfinite(F['slope'])]; ax[4].hist(v, 150, range=tuple(np.percentile(v, [0.1, 99.9])), color='0.5', log=True); ax[4].axvline(S['threshold'], color='k', ls='--'); ax[4].set_title('Slope of all pixels (dashed: threshold)'); ax[4].set_xlabel('slope'); ax[4].set_ylabel('pixels')
    rr = np.unique(np.linspace(0, m.npix - 1, 48).astype(int)); x = feat.to_x(np.concatenate([m.rows(r, r + 1)[0] for r in rr]), m)[1]; fw = (m.fw * m.nm_per_count).astype(np.float32); Pz = calib.position(fw, cal); i0 = int(np.argmin(Pz)); fb = fw - fw[30:147].mean(); x = x - x[:, 30:147].mean(1, keepdims=True); x = x - ((x[:, 30:147] @ fb[30:147]) / (fb[30:147] ** 2).sum())[:, None] * fb[None]; s_ = st[rr].ravel()
    for mk, c, n in (((s_, 'C3', 'stiff'), (~s_, 'C0', 'soft')) if S['two'] else ((np.ones_like(s_), '0.3', 'all pixels'),)):
        if mk.sum() > 5: xm = np.median(x[mk], 0); zt = Pz + xm - Pz.min(); ax[5].plot(zt[:i0], m.k * xm[:i0], c, label=n + ', approach'); ax[5].plot(zt[i0:], m.k * xm[i0:], c, ls='--', label=n + ', way back')
    ax[5].legend(fontsize=8); ax[5].set_title('Median force curve'); ax[5].set_xlabel('tip height (nm)'); ax[5].set_ylabel('force (nN)')
    if K is None:
        for a in ax[6:]: a.text(.5, .5, 'Contact point not given:\nsee the warnings', ha='center', va='center'); a.axis('off')
    else:
        g = {c: mask[np.ix_(K['C']['iy'], K['C']['ix'])].ravel() for c, mask in cls.items()}; contact_map.draw_map(ax[6], K['C'], K['T'], um, um * m.npix / m.ny); contact_map.draw_curves(ax[7], K['C'], K['T'], [(c, dict(soft='C0', stiff='C3').get(c, '0.3'), v) for c, v in g.items()])
    fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format='png', dpi=75); plt.close(fig); return b.getvalue()


CSS = '<meta charset="utf-8"><meta name="viewport" content="width=device-width"><style>body{font:15px/1.5 sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222}table{border-collapse:collapse;margin:1em 0}td,th{border-bottom:1px solid #ddd;padding:4px 12px;text-align:left}img{width:100%}.n{border-left:5px solid #c0392b;padding:2px 10px;margin:6px 0}.c{border-left:5px solid #d9a400;padding:2px 10px;margin:6px 0}.v{font-size:1.25em;font-weight:bold}</style>'

def num(v, e):
    if not (np.isfinite(v) and np.isfinite(e)): return '-'
    d = int(np.clip(1 - np.floor(np.log10(max(e, 1e-6))), 0, 3)) if e < 10 else 0; return '%.*f &plusmn; %.*f' % (d, v, d, e)

def page(R, png):
    E = html.escape; T = R['tests']; C = R['calibration']; K = R['contact']; H = R['thinning']; o = [CSS, '<title>%s</title><h1>WaveMode map: %s</h1>' % (E(R['name']), E(R['name'])), '<p class="v">%s</p>' % E(R['verdict'])]
    o += ['<div class="%s"><b>%s.</b> %s</div>' % (w[0][0], w[0].capitalize(), E(w[1])) for w in sorted(R['warnings'], key=lambda w: w[0] != 'not supported')]
    o.append('<img src="data:image/png;base64,%s">' % base64.b64encode(png).decode()); o.append('<h2>Numbers</h2><table><tr><th>Quantity</th><th>Region</th><th>Median</th><th>of which: place to place / scan direction / calibration</th></tr>')
    o += ['<tr><td>%s</td><td>%s</td><td><b>%s</b> %s</td><td>%.2g / %.2g / %.2g</td></tr>' % (r['quantity'], r['region'], num(r['value'], r['pm']), r['unit'], r['place'], r['direction'], r['calibration']) for r in R['rows']]
    if R['two']: o.append('<tr><td>Share of the stiff region</td><td>map</td><td><b>%.1f</b> (%.1f to %.1f) %%</td><td>range: threshold moved by a quarter of the gap each way</td></tr>' % (100 * R['share'], 100 * R['share_range'][0], 100 * R['share_range'][1]))
    if R.get('regions'):
        N = R['regions']; o.append('</table><h2>Regions</h2><p>Regions are not materials: a small disc reads softer than a large area of the same polymer, because the tip also feels the matrix around it.</p><table><tr><th>Region</th><th>Share of the map</th><th>Slope</th><th>Adhesion</th></tr>')
        o += ['<tr><td>%s%s</td><td>%.1f %%</td><td>%.2f</td><td>%.1f nN</td></tr>' % (n, '' if n != 'discs' else ': %d, median diameter %.0f nm' % (N['discs'], N['diameter_nm']) if N['count_supported'] else ': %d outlined, number not supported' % N['discs'], 100 * q['share'], q['slope'], q['adhesion_nN']) for n, q in N['regions'].items()]; o.append('</table><h2>Contact point</h2><table>')
    for c, q in (K['regions'] if K else {}).items():
        if 'depth_nm' in q: o.append('<tr><td>Depth after first touch</td><td>%s</td><td><b>%.1f</b> nm (middle half of the pixels: %.1f to %.1f)</td><td>first touch at sample %.0f of 612; no error is given, because no reference exists on real curves</td></tr>' % (c, q['depth_nm'], *q['depth_spread'], q['first_touch']))
    o.append('</table><p>The interval of "place to place" is a 95 % block bootstrap; scan direction is half the forward-backward difference; calibration is the height factor and the force scale. The force scale is taken as &plusmn; 3.4 %, the scatter of seven recalibrations of one probe; a common error of the spring constant, often larger, is NOT included.</p><h2>Checks</h2><ul>')
    if T: o.append('<li>Stiff against soft: gap %.2f in slope, %.1f widths apart; forward-backward agreement %.2f; explained by lines %.0f %%, by columns %.0f %%; adhesion differs: %s.</li>' % (T['gap'], T['separation'], T['repeat'], 100 * T['line'], 100 * T['column'], 'yes' if T['adhesion_differs'] else 'no'))
    o.append('<li>Height calibration: factor %.3f &plusmn; %.0f %%, phase %.1f degrees; source: %s.</li>' % (C['a'], 100 * C['rel'], C['phi'], E(C['source'])))
    if K: o.append('<li>Contact point: first touch (the gap closes) by the joint network, %d x %d pixels; refused: %s.</li>' % (*K['pixels'], ', '.join('%s %.0f %%' % (c, 100 * q['refused']) for c, q in K['regions'].items())))
    if H: o.append('<li>Data saving: with a low-pass filter first and then 1 point in %d per curve, %.1f %% of the pixels stay in the same region and the adhesion moves by %.3f nN. Without the filter: %.1f %% and %.3f nN; not advised, because on other maps the slope then fails.</li>' % (H['step'], 100 * H['filter']['same_region'], H['filter']['adhesion_nN'], 100 * H['drop']['same_region'], H['drop']['adhesion_nN']))
    o.append('<li>File: %s; %g um, %d x %d pixels, %d points per curve, %.1f kHz; probe %s, %.3f N/m; analysed in %.0f s.</li></ul>' % (E(R['file']), R['size_um'], *R['pixels'], R['points'], R['frequency_Hz'] / 1e3, E(R['probe']), R['k'], R['seconds'])); return '\n'.join(o)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('paths', nargs='+'); ap.add_argument('--out', default='reports'); ap.add_argument('--reference', help='.nhf map on a hard sample (sapphire, silicon) with the same probe: gives the height calibration'); a = ap.parse_args(); ref = reference(a.reference) if a.reference else None; os.makedirs(a.out, exist_ok=True); fs = []
    for p in a.paths: fs += sorted(glob.glob(os.path.join(p, '**', '*.nhf'), recursive=True)) if os.path.isdir(p) else [p]
    if not fs: sys.exit('no .nhf file found in: ' + ', '.join(a.paths))
    ok, bad = [], []; used = set()
    for f in fs:
        n = os.path.splitext(os.path.basename(f))[0]
        while n in used: n += '_2'
        used.add(n)
        try: R, png = analyse(f, n, ref)
        except NotWaveMode as e: bad.append((os.path.basename(f), str(e))); print('SKIPPED %s: %s' % (n, e), flush=True); continue
        except Exception as e: bad.append((os.path.basename(f), 'error: %r' % e)); traceback.print_exc(); print('FAILED %s: %r' % (n, e), flush=True); continue
        open(os.path.join(a.out, n + '.html'), 'w').write(page(R, png)); json.dump(R, open(os.path.join(a.out, n + '.json'), 'w'), indent=1); ok.append(R)
        print('OK %s (%.0f s): %s %d not supported, %d cautions' % (n, R['seconds'], R['verdict'], sum(w[0] == 'not supported' for w in R['warnings']), sum(w[0] == 'caution' for w in R['warnings'])), flush=True)
    val = lambda R, q, c: next((num(r['value'], r['pm']) for r in R['rows'] if r['quantity'].startswith(q) and r['region'] in (c, 'all')), '-'); E = html.escape
    o = [CSS, '<title>WaveMode reports</title><h1>WaveMode maps</h1><table><tr><th>File</th><th>Verdict</th><th>Slope soft / stiff</th><th>Adhesion soft / stiff (nN)</th><th>Claims not supported</th></tr>']
    o += ['<tr><td><a href="%s.html">%s</a></td><td>%s</td><td>%s / %s</td><td>%s / %s</td><td>%d</td></tr>' % (E(R['name']), E(R['name']), E(R['verdict']), val(R, 'In-c', 'soft'), val(R, 'In-c', 'stiff'), val(R, 'Adh', 'soft'), val(R, 'Adh', 'stiff'), sum(w[0] == 'not supported' for w in R['warnings'])) for R in ok]
    o.append('</table>' + ('<h2>Files not analysed</h2><ul>' + ''.join('<li>%s: %s</li>' % (E(f), E(w)) for f, w in bad) + '</ul>' if bad else '')); open(os.path.join(a.out, 'index.html'), 'w').write('\n'.join(o))
    print('%d analysed, %d not; open %s' % (len(ok), len(bad), os.path.join(a.out, 'index.html'))); sys.exit(0 if ok else 1)


if __name__ == '__main__': main()

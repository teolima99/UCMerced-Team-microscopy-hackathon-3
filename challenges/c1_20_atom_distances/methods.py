"""The methods compared: image -> positions (x, y in pixels) and kind (1 = In, 0 = Se)."""
import numpy as np
import fit as F


def ours(I, i, **k): r = F.fit(I, **k); return r["p"], r["g"]


def atomap(I, i, start=None, gauss=True):
    """Atomap as in its manual: peak finding, centre of mass, then a 2-D Gaussian per column on the raw image."""
    import warnings; warnings.filterwarnings("ignore"); import hyperspy.api as hs, atomap.api as am, logging; logging.disable(50); hs.preferences.General.show_progressbar = False
    s = hs.signals.Signal2D(I - I.min()); q = am.get_atom_positions(s, separation=10, pca=False) if start is None else start; L = am.Sublattice(q, image=s.data); L.find_nearest_neighbors(); L.refine_atom_positions_using_center_of_mass(show_progressbar=False)
    if gauss: L.refine_atom_positions_using_2d_gaussian(show_progressbar=False)
    p = np.stack([L.x_position, L.y_position], 1); a = np.array(L.atom_amplitude_max_intensity if hasattr(L, "atom_amplitude_max_intensity") else [1.] * len(p), float); J = F.gaussian_filter(I, 2.); c = np.clip(p.round().astype(int), 0, 255); return p, F.kinds(J[c[:, 1], c[:, 0]], p)


def learned(I, i): import_ = __import__("learn"); return import_.locate(I)


RUN = dict(learned=learned, varied=lambda I, i: __import__("learn").locate(I, "unet_varied.pt"), ours=ours, crystal=lambda I, i: ours(I, i, three=True, crystal=True), three=lambda I, i: ours(I, i, three=True), threenl=lambda I, i: ours(I, i, three=True, lines=False), nolines=lambda I, i: ours(I, i, lines=False), atomap=atomap, atomap_com=lambda I, i: atomap(I, i, gauss=False), atomap_start=lambda I, i: atomap(I, i, start=F.fit(I)["p"]))

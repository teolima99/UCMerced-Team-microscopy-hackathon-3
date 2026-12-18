"""How much do Atomap's numbers depend on its settings? python atomap_settings.py gap|test     (all start from the columns of fit.py, same scoring as compare.py)
window x   one Gaussian per column, fitted inside x times the distance to the nearest neighbour (x = 0.4 is Atomap's default and the row of the README)
In first   the bright In columns are fitted first (window 0.3) and subtracted from the image, then the Se columns on what is left; `twice` repeats it once"""
import sys, warnings, logging; warnings.filterwarnings("ignore")
import numpy as np, fit as F, compare


def refine(q, I, w):
    import atomap.api as am
    L = am.Sublattice(q, image=I); L.find_nearest_neighbors(); L.refine_atom_positions_using_center_of_mass(percent_to_nn=min(w, .25), show_progressbar=False); L.refine_atom_positions_using_2d_gaussian(percent_to_nn=w, show_progressbar=False); return L


def xy(L): return np.stack([L.x_position, L.y_position], 1)


def run(I, two):
    from atomap.tools import remove_atoms_from_image_using_2d_gaussian as without
    I = I - I.min(); r = F.fit(I); q, g = r["p"], r["g"]; o = {f"window {w}": xy(refine(q, I, w)) for w in (.4, .3, .2)}
    if two:
        a = refine(q[g == 1], I, .3); b = refine(q[g != 1], np.asarray(without(I, a, show_progressbar=False)), .4); o["In first"] = np.r_[xy(a), xy(b)]
        a = refine(xy(a), np.asarray(without(I, b, show_progressbar=False)), .3); b = refine(xy(b), np.asarray(without(I, a, show_progressbar=False)), .4); o["In first, twice"] = np.r_[xy(a), xy(b)]
    return o


if __name__ == "__main__":
    import hyperspy.api as hs; logging.disable(50); hs.preferences.General.show_progressbar = False
    s = sys.argv[1]; I, _ = compare.load(s); R = [run(i, s == "gap") for i in I]; c = np.load(compare.new(s))["info"][:, 0] if s == "gap" else np.zeros(len(I))
    for k in R[0]:
        Q = compare.score(s, [r[k] for r in R]); e = np.array([(q["got"] - q["true"])[q["k"] == 3].mean() for q in Q]); C = np.array([e[c == u].mean() for u in np.unique(c)])
        print("%-16s missed %.2f%%  gap error of the images %+.2f +- %.2f" % (k, 100 * sum(q["miss"] for q in Q) / sum(q["n"] for q in Q), e.mean(), e.std()) + (("  crystals %s rms %.2f, after subtracting their mean %.2f" % (C.round(1), np.sqrt((C ** 2).mean()), C.std())) if s == "gap" else ""), flush=True)
    print("DONE", s)

"""Electron scattering factors (A) of the neutral atoms used in orient.py, computed from printed coefficients:
I. Lobato, Z. Zhang, S. Van Aert and A. I. Kirkland (2026), arXiv:2608.14934 (CC BY 4.0), Table 4 and equation 24. They extend
the parametrisation of Lobato & Van Dyck (2014), Acta Cryst. A70, 636. a in A, b in A^2, g = 1/d in 1/A.
    python scattering.py     # prints the table, and the number of electrons that the coefficients give back"""
import numpy as np

# pairs a, b; the last pair of each element is the Dirac-Pade term
AB = {
    "O": [5.1228875e-1, 2.0912631, 5.2070147e-1, 1.0646149, 9.4734151e-3, 4.9166758e-2,
          1.8056163e-4, 2.0717798e-2, -3.2598168e-2, 1.9222654e-1],
    "Mg": [-4.7448048e-1, 2.8316107, 4.6191892e-1, 4.4240943e-1, -3.2046046e-2, 1.0214885e-1,
           5.4142224e-3, 2.7658477e-2, 9.6374139e-4, 1.4832207e-2, 9.2171476e-8, 1.5003043e-3,
           1.7619424, 5.4178319],
    "Fe": [7.0230317e-1, 7.5181889e-1, 8.3533907e-1, 3.2435864e-1, -5.6077504e-1, 1.6807239e-1,
           3.0316752e-1, 4.2038754e-2, -1.8258946e-1, 3.3159520e-2, 1.3583599e-3, 5.2365381e-3,
           8.2473831e-5, 2.5335010e-3, 4.9752497e-8, 2.3198598e-4, 1.6564530, 5.1971621],
    "Zn": [4.6339345, 4.7636323, -2.7095101, 4.0370960, 4.7120509e-1, 8.8288271e-1,
           7.8449333e-1, 3.2199585e-1, -3.5460329e-1, 7.9062603e-2, 2.2287442e-1, 4.5984972e-2,
           5.1016523e-4, 2.8459364e-3, 1.8186822e-7, 2.6781141e-4, -1.0427473e-2, 1.1079346e-2],
    "Ag": [1.5655822, 1.6719519, 1.6641914, 5.5230409e-1, -1.5830928, 1.4254725e-1,
           2.2877417, 7.1759619e-2, -1.1846404, 4.8972413e-2, 7.7305935e-2, 1.3555302e-2,
           -1.6468508e-2, 5.9605073e-3, 2.1717527e-3, 3.1517239e-3, 1.6904566e-4, 1.0429713e-3,
           2.1311058e-7, 1.0630818e-4, 1.0155932, 5.9109206],
    "Au": [1.7977639, 5.1278820, 1.8596133, 1.7377968, 1.6605293, 5.8989942e-1,
           -2.1764800, 1.4181055e-1, 3.4279218, 8.7959312e-2, -1.6481709, 4.5139786e-2,
           1.2087744, 1.3059288e-2, -3.9475035e-2, 4.9815131e-3, -3.5318036e-3, 1.8412735e-3,
           2.4720302e-4, 5.8156555e-4, 6.2682648e-6, 1.3261556e-4, 1.1631993e-8, 8.7620319e-6,
           -5.3192800e-1, 7.9421168e-3]}


def f_e(element, g):
    """Scattering factor (A) at g (1/A)."""
    c = np.reshape(AB[element], (-1, 2))
    (a, b), (A, B) = c[:-1].T, c[-1]
    g2 = np.asarray(g, float)[..., None] ** 2
    x = B * g2[..., 0]
    return (a * (2 + b * g2) / (1 + b * g2) ** 2).sum(-1) + A * (3 + 3 * x + x * x) / (1 + x) ** 3


def electrons(element):
    """X-ray scattering factor at g = 0 (equation 28): the atomic number if the coefficients are copied right."""
    c = np.reshape(AB[element], (-1, 2))
    return 2 * np.pi ** 2 * 0.529177 * float((c[:, 0] / c[:, 1]).sum())


if __name__ == "__main__":
    for el in AB:
        print("%-2s %.3f electrons" % (el, electrons(el)), np.round(f_e(el, np.arange(25) * 0.05), 4).tolist())

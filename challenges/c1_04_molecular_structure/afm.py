"""Molecule geometry from SMILES and a constant-height df stack from the Probe-Particle Model (ppafm)."""
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

PIX = 0.2          # Angstrom per pixel of every simulated image
SIZE = 24.0        # Angstrom, side of the square scan
Z_FAR, Z_CLOSE, DZ = 8.6, 5.6, 0.1   # tip-anchor heights above the molecular plane (Angstrom)
AMP_STEPS = 10     # oscillation amplitude = AMP_STEPS * DZ (peak to peak)

_afm = {}


def geometry(smiles, seed=0, tilt_deg=(0.0, 0.0), rot_deg=0.0):
    """3D geometry (MMFF), molecular plane = xy, bulkiest side up, centred on the heavy atoms.
    Returns xyz (N,3), atomic numbers (N,), Gasteiger charges (N,)."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise ValueError("no 3D geometry for " + smiles)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    AllChem.ComputeGasteigerCharges(mol)
    xyz = mol.GetConformer().GetPositions()
    Z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    q = np.nan_to_num(np.array([a.GetDoubleProp("_GasteigerCharge") for a in mol.GetAtoms()]))
    heavy = Z > 1
    xyz = xyz - xyz[heavy].mean(0)
    _, _, vt = np.linalg.svd(xyz[heavy])          # principal axes: long, short, normal
    if np.linalg.det(vt) < 0:
        vt[2] *= -1
    xyz = xyz @ vt.T
    if abs(xyz[:, 2].min()) > xyz[:, 2].max():     # the atom farthest from the plane points to the tip
        xyz[:, 1:] *= -1
    for axis, deg in zip((0, 1, 2), (*tilt_deg, rot_deg)):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        i, j = [(1, 2), (0, 2), (0, 1)][axis]
        R = np.eye(3); R[i, i] = c; R[i, j] = -s; R[j, i] = s; R[j, j] = c
        xyz = xyz @ R.T
    return xyz, Z, q


def _simulator(k_lat, amp_steps):
    if "sim" not in _afm:
        from ppafm.ocl import oclUtils as oclu
        from ppafm.ocl import field as FFcl, relax as oclr
        from ppafm.ocl.AFMulator import AFMulator
        names = [p.name for p in oclu.get_platforms()]
        want = os.environ.get("PPAFM_PLATFORM", "Portable")      # CPU OpenCL by default
        env = oclu.OCLEnvironment(i_platform=[i for i, n in enumerate(names) if want in n][0])
        FFcl.init(env); oclr.init(env)
        _afm["sim"] = AFMulator(pixPerAngstrome=8, npbc=(0, 0, 0))
    sim = _afm["sim"]
    n = int(round(SIZE / PIX))
    nz = int(round((Z_FAR - Z_CLOSE) / DZ))
    sim.setScanWindow(((0, 0, Z_CLOSE), (SIZE, SIZE, Z_FAR)), (n, n, nz), amp_steps)
    sim.setLvec(None, 8)
    sim.setStiffness([k_lat, k_lat, 0.0, 30.0])
    return sim


def simulate(xyz, Z, q, k_lat=0.25, q_scale=1.0, amp_steps=AMP_STEPS, shift=(0.0, 0.0)):
    """df stack [height, y, x], heights from far to close, and the tip-anchor height of each image."""
    sim = _simulator(k_lat, amp_steps)
    sim.setQs([-10 * q_scale, 20 * q_scale, -10 * q_scale, 0], [0.1, 0, -0.1, 0])   # CO-like quadrupole
    pos = xyz + np.array([SIZE / 2 + shift[0], SIZE / 2 + shift[1], 0.0])
    X = sim(pos.astype(np.float32), Z.astype(np.int32), q.astype(np.float32))
    stack = np.transpose(X, (2, 1, 0)).astype(np.float32)
    nz = stack.shape[0]
    heights = Z_FAR - DZ * (np.arange(nz) + (amp_steps - 1) / 2.0)     # centre of the oscillation
    return stack, heights.astype(np.float32)

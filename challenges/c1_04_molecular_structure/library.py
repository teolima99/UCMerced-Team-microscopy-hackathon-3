"""Aromatic cores with one open site, and the side groups tried on it."""

# side group written as a SMILES branch
GROUPS = {
    "H": "[H]", "CH3": "C", "OH": "O", "NH2": "N", "F": "F", "Cl": "Cl", "Br": "Br",
    "CN": "C#N", "CHO": "C=O", "OCH3": "OC",
}

# cores used to set the confidence scale (calibration) and cores kept apart for the test
CORES_CAL = {
    "naphthalene": "c1ccc2cc({R})ccc2c1",
    "phenanthrene": "c1ccc2c(c1)ccc1cc({R})ccc12",
    "pyrene": "c1cc2ccc3cc({R})cc4ccc(c1)c2c34",
    "triphenylene": "c1ccc2c(c1)c1ccccc1c1cc({R})ccc21",
    "carbazole": "c1ccc2c(c1)[nH]c1cc({R})ccc12",
    "dibenzothiophene": "c1ccc2c(c1)sc1cc({R})ccc12",
}
CORES_TEST = {
    "anthracene": "c1ccc2cc3cc({R})ccc3cc2c1",
    "tetracene": "c1ccc2cc3cc4cc({R})ccc4cc3cc2c1",
    "perylene": "c1cc2cc({R})cc3c4cccc5cccc(c(c1)c23)c54",
    "coronene": "c1cc2ccc3ccc4ccc5ccc6cc({R})c1c1c2c3c4c5c61",
    "fluorene": "c1ccc2c(c1)Cc1cc({R})ccc12",
    "dibenzofuran": "c1ccc2c(c1)oc1cc({R})ccc12",
    "acridine": "c1ccc2nc3cc({R})ccc3cc2c1",
    "quinoline": "c1ccc2nc({R})ccc2c1",
}


def smiles(core, group):
    return {**CORES_CAL, **CORES_TEST}[core].replace("{R}", GROUPS[group])


# measured molecules: candidate structures proposed for each
PTCDA_CANDIDATES = {
    "PTCDA (anhydride)": "O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56",
    "PTCDI (imide N-H)": "O=C1NC(=O)c2ccc3c4ccc5C(=O)NC(=O)c6ccc(c7ccc1c2c37)c4c56",
    "N,N'-dimethyl imide": "O=C1N(C)C(=O)c2ccc3c4ccc5C(=O)N(C)C(=O)c6ccc(c7ccc1c2c37)c4c56",
    "perylene (no groups)": "c1cc2cccc3c4cccc5cccc(c(c1)c23)c54",
    "tetra-aldehyde": "O=Cc1ccc2c3ccc(C=O)c4c(C=O)ccc(c5ccc(C=O)c1c25)c34",
    "tetra-methyl": "Cc1ccc2c3ccc(C)c4c(C)ccc(c5ccc(C)c1c25)c34",
    "tetra-acid": "OC(=O)c1ccc2c3ccc(C(=O)O)c4c(C(=O)O)ccc(c5ccc(C(=O)O)c1c25)c34",
    "NTCDA (naphthalene core)": "O=C1OC(=O)c2ccc3C(=O)OC(=O)c4ccc1c2c34",
}

_TOAT = "N12c3c4cc({A})cc3Oc3cc({B})cc(c31)Oc1cc({C})cc(c12)O4"   # assumed: halogens para to N


def _toat(a, b, c):
    return _TOAT.replace("{A}", a).replace("{B}", b).replace("{C}", c)


TOAT_CANDIDATES = {
    "Br Br Cl": _toat("Br", "Br", "Cl"), "Br Br Br": _toat("Br", "Br", "Br"),
    "Br Cl Cl": _toat("Br", "Cl", "Cl"), "Cl Cl Cl": _toat("Cl", "Cl", "Cl"),
    "Br Br H": _toat("Br", "Br", "[H]"), "Br Cl H": _toat("Br", "Cl", "[H]"),
    "Cl Cl H": _toat("Cl", "Cl", "[H]"), "Br H H": _toat("Br", "[H]", "[H]"),
    "Cl H H": _toat("Cl", "[H]", "[H]"), "H H H": _toat("[H]", "[H]", "[H]"),
}

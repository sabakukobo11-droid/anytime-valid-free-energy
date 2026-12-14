# -*- coding: utf-8 -*-
"""Alanine dipeptide (ACE-ALA-NME): constants, starting structure, restraint energy.

amber14 + OBC2 implicit solvent, 300 K; harmonic restraint on the phi dihedral.
"""
import math

import numpy as np
from openmm import unit

T = 300.0 * unit.kelvin
KT = (unit.MOLAR_GAS_CONSTANT_R * T).value_in_unit(unit.kilojoule_per_mole)  # kJ/mol
K_RES = 200.0  # kJ/mol/rad^2, restraint on phi
DT = 2.0 * unit.femtosecond
FRICTION = 1.0 / unit.picosecond


def _place(a, b, c, bond, angle, torsion):
    """NeRF: position of d given a,b,c, |cd|=bond, angle bcd, torsion abcd (degrees)."""
    angle, torsion = math.radians(angle), math.radians(torsion)
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-bond * math.cos(angle),
                   bond * math.sin(angle) * math.cos(torsion),
                   bond * math.sin(angle) * math.sin(torsion)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def build_heavy(phi=-80.0, psi=150.0):
    """Heavy-atom coordinates (nm) of ACE-ALA-NME with standard geometry."""
    x = {}
    x["ACE_CH3"] = np.array([0.0, 0.0, 0.0])
    x["ACE_C"] = np.array([0.152, 0.0, 0.0])
    x["ACE_O"] = _place(np.array([0.0, 0.1, 0.0]), x["ACE_CH3"], x["ACE_C"], 0.123, 121.0, 0.0)
    x["N"] = _place(x["ACE_O"], x["ACE_CH3"], x["ACE_C"], 0.133, 116.0, 180.0)
    x["CA"] = _place(x["ACE_CH3"], x["ACE_C"], x["N"], 0.146, 122.0, 180.0)   # omega
    x["C"] = _place(x["ACE_C"], x["N"], x["CA"], 0.152, 111.0, phi)
    x["CB"] = _place(x["C"], x["N"], x["CA"], 0.153, 110.0, -122.0)
    x["NME_N"] = _place(x["N"], x["CA"], x["C"], 0.133, 116.0, psi)
    x["O"] = _place(x["NME_N"], x["CA"], x["C"], 0.123, 121.0, 180.0)
    x["NME_C"] = _place(x["CA"], x["C"], x["NME_N"], 0.146, 122.0, 180.0)
    return x


def make_pdb(path):
    x = build_heavy()
    rows = [("ACE", 1, "CH3", "ACE_CH3", "C"), ("ACE", 1, "C", "ACE_C", "C"), ("ACE", 1, "O", "ACE_O", "O"),
            ("ALA", 2, "N", "N", "N"), ("ALA", 2, "CA", "CA", "C"), ("ALA", 2, "CB", "CB", "C"),
            ("ALA", 2, "C", "C", "C"), ("ALA", 2, "O", "O", "O"),
            ("NME", 3, "N", "NME_N", "N"), ("NME", 3, "C", "NME_C", "C")]
    with open(path, "w") as f:
        for i, (res, rid, name, key, el) in enumerate(rows, 1):
            p = x[key] * 10.0
            f.write("ATOM  %5d %-4s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n"
                    % (i, " " + name if len(name) < 4 else name, res, rid, p[0], p[1], p[2], el))
        f.write("END\n")


def restraint_energy(phi, phi0):
    """Restraint energy in units of kT, phi and phi0 in radians (array-friendly)."""
    a = np.abs(phi - phi0)
    d = np.minimum(a, 2 * np.pi - a)
    return 0.5 * K_RES * d ** 2 / KT

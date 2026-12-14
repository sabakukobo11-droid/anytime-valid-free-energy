# -*- coding: utf-8 -*-
"""Many independent copies of alanine dipeptide in one OpenMM system.

Copies sit on a grid SPACING nm apart (amber14 + OBC2, nonbonded cutoff CUTOFF nm, no
periodicity). A flat-bottom restraint on each copy's centre of mass (zero within COM_R of its
grid site) keeps copies apart, so no atom pair of different copies is ever within the cutoff:
the copies are exactly independent. The COM restraint depends only on the centre of mass and
does not change the internal-coordinate distribution. The COM-motion remover is off. Each copy has its own phi restraint with centre
c0 + s*dc (per-copy c0, dc; global s in [0, 1]).
"""
import math
import os

import numpy as np
import openmm as mm
from openmm import app, unit

import ala2

SPACING = 12.0  # nm
COM_R = 3.0     # nm, flat-bottom radius (2*COM_R + 2*0.6 + CUTOFF < SPACING)
CUTOFF = 3.0    # nm: larger than any intramolecular distance, smaller than SPACING -> copies exactly independent


def build_multi(n, c0, dc, platform="OpenCL", threads=2, seed=1, dt=None):
    pdb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ala2_heavy.pdb")
    if not os.path.exists(pdb_path):
        ala2.make_pdb(pdb_path)
    pdb = app.PDBFile(pdb_path)
    ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    one = app.Modeller(pdb.topology, pdb.positions)
    one.addHydrogens(ff)
    base = np.array(one.positions.value_in_unit(unit.nanometer))
    mod = app.Modeller(app.Topology(), [])
    side = int(math.ceil(n ** (1 / 3)))
    for k in range(n):
        shift = SPACING * np.array([k % side, (k // side) % side, k // side ** 2])
        mod.add(one.topology, [mm.Vec3(*p) for p in base + shift] * unit.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.CutoffNonPeriodic,
                             nonbondedCutoff=CUTOFF * unit.nanometer, constraints=app.HBonds,
                             removeCMMotion=False)
    natom = len(base)
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(natom)]
    com0 = (np.array(masses)[:, None] * base).sum(0) / sum(masses)
    fb = mm.CustomCentroidBondForce(1, "0.5*k_com*max(0, d-r0)^2; d=sqrt((x1-xs)^2+(y1-ys)^2+(z1-zs)^2)")
    fb.addGlobalParameter("k_com", 1000.0)
    fb.addGlobalParameter("r0", COM_R)
    for p_ in ("xs", "ys", "zs"):
        fb.addPerBondParameter(p_)
    for k in range(n):
        site = com0 + SPACING * np.array([k % side, (k // side) % side, k // side ** 2])
        g = fb.addGroup(list(range(k * natom, (k + 1) * natom)))
        fb.addBond([g], [float(v) for v in site])
    fb.setForceGroup(2)
    system.addForce(fb)
    names = [(a.residue.index % 3, a.name) for a in one.topology.atoms()]
    loc = {nm: i for i, nm in enumerate(names)}
    phi_local = (loc[(0, "C")], loc[(1, "N")], loc[(1, "CA")], loc[(1, "C")])
    res = mm.CustomTorsionForce("0.5*k_res*d^2; d=min(a, 2*pi-a); a=abs(theta-(c0+s*dc)); pi=3.141592653589793")
    res.addGlobalParameter("k_res", ala2.K_RES)
    res.addGlobalParameter("s", 0.0)
    res.addPerTorsionParameter("c0")
    res.addPerTorsionParameter("dc")
    phi_ids = []
    for k in range(n):
        ids = [k * natom + i for i in phi_local]
        phi_ids.append(ids)
        res.addTorsion(*ids, [float(c0[k]), float(dc[k])])
    res.setForceGroup(1)
    system.addForce(res)
    integ = mm.LangevinMiddleIntegrator(ala2.T, ala2.FRICTION, ala2.DT if dt is None else dt)
    integ.setRandomNumberSeed(seed)
    plat = mm.Platform.getPlatformByName(platform)
    props = {"Threads": str(threads)} if platform == "CPU" else {}
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=500)
    ctx.setVelocitiesToTemperature(ala2.T, seed)
    return ctx, integ, np.array(phi_ids)


def dihedrals(pos, ids):
    """Vectorised dihedral angles; pos (N,3) nm, ids (n,4)."""
    p0, p1, p2, p3 = (pos[ids[:, j]] for j in range(4))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1)[:, None]
    v = b0 - np.sum(b0 * b1n, 1)[:, None] * b1n
    w = b2 - np.sum(b2 * b1n, 1)[:, None] * b1n
    x = np.sum(v * w, 1)
    y = np.sum(np.cross(b1n, v) * w, 1)
    return np.arctan2(y, x)


def get_phis(ctx, ids):
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    return dihedrals(pos, ids)


def switch_all(ctx, integ, ids, c0, dc, n_switch, steps_per):
    """All copies switch together (s: 0 -> 1); returns per-copy work in kT.
    Uses the same protocol as ala2.switch: steps, then the restraint-energy jump."""
    ctx.setParameter("s", 0.0)
    w = np.zeros(len(ids))
    for k in range(n_switch):
        integ.step(steps_per)
        phi = get_phis(ctx, ids)
        s0, s1 = k / n_switch, (k + 1) / n_switch
        w += ala2.restraint_energy(phi, c0 + s1 * dc) - ala2.restraint_energy(phi, c0 + s0 * dc)
        ctx.setParameter("s", s1)
    ctx.setParameter("s", 0.0)
    return w

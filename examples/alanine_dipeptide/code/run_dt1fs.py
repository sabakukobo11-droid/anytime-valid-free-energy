# -*- coding: utf-8 -*-
"""Time-step check: run.py with dt = 1 fs, hard system only, all copies on it.
Production run: independent copies in one OpenCL context (see multi.py).

Phase R (reference): restraint windows every 10 deg from -150 to +60 deg, COPIES_PER_WIN
copies each; burn-in, then phi every 0.1 ps for REF_PS.  -> results_dt1fs/ref_w<deg>.npy (copies x samples)
Phase N (nonequilibrium): for the hard system, NC copies start at phi_a (forward) and NC
at phi_b (reverse). Each cycle: GAP_PS of equilibrium dynamics, save state, switch all copies
(2 ps, 100 restraint jumps), record work, restore the saved state. -> results_dt1fs/work.csv
Lines: system,cycle,copy,F_work,R_work  (kT). Pair (cycle, copy) = forward copy + reverse copy.
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multi  # noqa: E402
from openmm import unit  # noqa: E402

SMOKE = bool(os.environ.get("SMOKE"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_dt1fs" if not SMOKE else "smoke_dt1fs")
os.makedirs(OUT, exist_ok=True)
STEP_PS = 0.001
DT = STEP_PS * unit.picosecond
WINDOWS = list(range(-70, 61, 10))
COPIES_PER_WIN = 6
BURN_PS = 500.0 if not SMOKE else 2.0
REF_PS = 2000.0 if not SMOKE else 2.0
SAMPLE_PS = 0.1
SYSTEMS = {"hard": (-70, 60)}
NC = 64                       # copies per direction -> 64 pairs per cycle (63 cycles -> 4032 pairs)
CYCLES = 63 if not SMOKE else 2
GAP_PS = 100.0 if not SMOKE else 1.0
N_SWITCH, STEPS_PER = 100, 20   # same 2 ps protocol, 100 jumps
log = open(os.path.join(OUT, "log.txt"), "a", buffering=1)


def say(m):
    log.write(time.strftime("%m-%d %H:%M:%S ") + m + "\n")


def steps(ps):
    return int(round(ps / STEP_PS))


# ---------- phase R ----------
if not all(os.path.exists(os.path.join(OUT, "ref_w%+04d.npy" % d)) for d in WINDOWS):
    c0 = np.radians(np.repeat(WINDOWS, COPIES_PER_WIN).astype(float))
    ctx, integ, ids = multi.build_multi(len(c0), c0, np.zeros_like(c0), "OpenCL", seed=301, dt=DT)
    say("phase R: %d copies, burn-in %.0f ps" % (len(c0), BURN_PS))
    integ.step(steps(BURN_PS))
    ns = int(REF_PS / SAMPLE_PS)
    phis = np.empty((len(c0), ns), dtype=np.float32)
    for i in range(ns):
        integ.step(steps(SAMPLE_PS))
        phis[:, i] = multi.get_phis(ctx, ids)
        if (i + 1) % (ns // 10) == 0:
            say("phase R %d%%" % (100 * (i + 1) // ns))
    for k, d in enumerate(WINDOWS):
        np.save(os.path.join(OUT, "ref_w%+04d.npy" % d), phis[k * COPIES_PER_WIN:(k + 1) * COPIES_PER_WIN])
    del ctx, integ
    say("phase R done")

# ---------- phase N ----------
wf = os.path.join(OUT, "work.csv")
done = 0
if os.path.exists(wf):
    done = len({l.split(",")[1] for l in open(wf) if l.startswith("hard")})
if done < CYCLES:
    c0, dc, tags = [], [], []
    for name, (a, b) in SYSTEMS.items():
        a, b = math.radians(a), math.radians(b)
        c0 += [a] * NC + [b] * NC
        dc += [b - a] * NC + [a - b] * NC
        tags.append(name)
    c0, dc = np.array(c0), np.array(dc)
    ctx, integ, ids = multi.build_multi(len(c0), c0, dc, "OpenCL", seed=402 + done, dt=DT)
    say("phase N: %d copies, burn-in %.0f ps, starting at cycle %d" % (len(c0), BURN_PS, done))
    integ.step(steps(BURN_PS))
    fh = open(wf, "a", buffering=1)
    t0 = time.time()
    for cyc in range(done, CYCLES):
        integ.step(steps(GAP_PS))
        st = ctx.getState(getPositions=True, getVelocities=True, getParameters=True)
        w = multi.switch_all(ctx, integ, ids, c0, dc, N_SWITCH, STEPS_PER)
        ctx.setState(st)
        for s_i, name in enumerate(tags):
            base = s_i * 2 * NC
            for j in range(NC):
                fh.write("%s,%d,%d,%.6f,%.6f\n" % (name, cyc, j, w[base + j], w[base + NC + j]))
        if (cyc + 1) % 5 == 0:
            say("cycle %d / %d (%.0f s/cycle)" % (cyc + 1, CYCLES, (time.time() - t0) / (cyc + 1 - done)))
    say("phase N done")

# Molecular example: alanine dipeptide

This example applies AV-BAR to nonequilibrium work from molecular dynamics of a force-field
model. It is not part of the manuscript; the manuscript results use exactly solvable trap
models.

## System and protocol

- Alanine dipeptide (ACE-ALA-NME, 22 atoms), amber14 with OBC2 implicit solvent, 300 K,
  OpenMM 8.6.1, Langevin dynamics (friction 1/ps), bonds to hydrogen constrained.
  Nonbonded cutoff 3 nm (non-periodic, reaction field).
- A harmonic restraint on the backbone dihedral phi (k = 200 kJ/mol/rad^2). Its centre is
  moved linearly in 2 ps (100 equal jumps). The work is the sum of the restraint-energy jumps.
- Two cases: phi0 from -150 deg to -70 deg (within one basin), and from -70 deg to +60 deg
  (across the barrier between basins).
- Reference dF: equilibrium sampling in restraint windows every 10 deg (6 molecules x 2 ns
  per window), neighbouring windows joined by BAR. The quoted error is a block bootstrap
  (200 ps blocks); the spread of independent per-molecule estimates is also reported.

## Independence of trajectories

AV-BAR assumes independent trajectories that start from equilibrium. A first attempt drew
starting points from one equilibrium trajectory at 2 ps intervals. Consecutive work values
were then correlated (lag-1 autocorrelation up to 0.5, because conformational memory lasts
about 100 ps), and the AV-BAR set was sometimes empty. Those data are not used.

The runs reported here place many copies of the molecule in one system (128 in the switching
runs) on a grid 12 nm apart. A flat-bottom restraint on each copy's centre of mass, zero
within 3 nm of its site, keeps different copies farther apart than the 3 nm cutoff (the margin
would cost over 300 kT of restraint energy to cross), so they do not interact and their
trajectories are independent. The restraint depends only on the centre of mass and does not change the
distribution of internal coordinates. Each copy is equilibrated for 500 ps, and successive
starting points of the same copy are 100 ps apart. The lag-1 autocorrelation of each copy's
work series, averaged over copies, is between -0.019 and 0.022 in all runs (standard errors 0.011-0.017).

In practice, too: starting points taken too close together along one equilibrium trajectory
violate the assumption. Since version 0.1.1, `avbar` warns when the
confidence set is empty, which can indicate such a violation.

## Results (time step 2 fs; `results_dt2fs/`)

4000 pairs per case (32 copies x 125 cycles). Units of kT; +/- values are one standard error.

| | -150 -> -70 deg | -70 -> +60 deg |
|---|---|---|
| Reference dF | -1.723 +/- 0.023 | 3.237 +/- 0.033 |
| Forward work: mean, s.d., skewness | -1.19, 0.99, -0.67 | 6.59, 2.39, -0.26 |
| BAR, all pairs | -1.728 +/- 0.013 | 3.325 +/- 0.038 |
| AV-BAR, all pairs | [-1.757, -1.684] | [3.212, 3.445] |
| 20 blocks of 200 pairs: AV-BAR contains reference | 19/20 | 19/20 |
| same: BAR (95%, inspected once at 200 pairs) contains reference | 17/20 | 19/20 |
| same: BAR inspected at 10 looks, misses at least once | 6/20 | 5/20 |
| AV-BAR width / BAR width at 200 pairs, mean (range) | 1.39 (1.18-1.52) | 1.38 (1.22-1.55) |

The mean width ratios are in the range found for the trap models in the manuscript (1.33-1.46 at
200 pairs). Twenty blocks are too few to estimate coverage precisely.

![intervals](results_dt2fs/fig_molecular.png)

Intervals for the first 2000 pairs, inspected every 20 pairs, relative to the reference.

## Time-step check (1 fs; `results_dt1fs/`)

In the barrier case, BAR on all 4000 pairs lies 0.088 +/- 0.050 kT above the reference.
With a finite time step, the protocol work of discretized Langevin dynamics does not satisfy
the work relations exactly (Sivak, Chodera and Crooks, Phys. Rev. X 3, 011007 (2013)), so the
barrier case was repeated with dt = 1 fs (4032 pairs, new reference):

| | dt = 2 fs | dt = 1 fs |
|---|---|---|
| Reference dF | 3.237 +/- 0.033 | 3.266 +/- 0.036 |
| BAR, all pairs | 3.325 +/- 0.038 | 3.316 +/- 0.037 |
| BAR - reference | 0.088 +/- 0.050 | 0.050 +/- 0.052 |
| AV-BAR, all pairs | [3.212, 3.445] | [3.207, 3.436] |
| 20 blocks: AV-BAR contains / BAR contains / BAR misses within 10 looks | 19 / 19 / 5 | 20 / 20 / 7 |

If the difference came from an error of order dt^2, it would shrink about fourfold. The two
differences cannot be distinguished statistically, so the check neither confirms nor rules
out a time-step effect. Combined, the difference is 0.07 +/- 0.04 kT. A systematic offset of
this size, from the time step or from an underestimated reference error (the per-molecule
spread gives +/- 0.055 at 1 fs), remains possible. In both runs the AV-BAR interval
contains the reference with all pairs and at every inspection of the first 2000 pairs.

## What this example does not show

Performance in explicit solvent, for binding or solvation free energies, or for larger
systems; precise coverage (see the manuscript for coverage on exactly solvable models).

## Reproducing

```
pip install openmm matplotlib
cd code
python run.py          # 2 fs, both cases (OpenCL; about 2 h on a laptop with integrated GPU)
python run_dt1fs.py    # 1 fs, barrier case (about 2.5 h)
python analyze.py ../results_dt2fs
ONLY=hard python analyze.py ../results_dt1fs
```

`SMOKE=1` runs a few-minute version. Files: `ala2.py` (structure, constants, restraint
energy), `multi.py` (many independent copies in one system), `run.py`, `run_dt1fs.py`,
`analyze.py`, `common.py`. Outputs: `work.csv` (case, cycle, copy, forward work, reverse
work, in kT), `ref_w<deg>.npy` (phi samples in radians, copies x samples, every 0.1 ps),
`summary_<case>.json`, `log.txt`.

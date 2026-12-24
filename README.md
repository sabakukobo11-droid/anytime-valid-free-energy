# Anytime-valid confidence sequences for free-energy differences from nonequilibrium work

Sabaku Kobo (independent researcher)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25069554.svg)](https://doi.org/10.5281/zenodo.25069554)

This repository contains the manuscript, code, and outputs for a confidence-sequence construction for free-energy differences ΔF estimated from nonequilibrium work. The construction uses only exact fluctuation identities: for one-directional data the Jarzynski factor exp(−β(W − ΔF₀)) is an e-value, and for paired forward/reverse data the Crooks theorem gives a bounded statistic with mean exactly zero at the true ΔF, on which a betting martingale yields an anytime-valid version of Bennett's acceptance ratio (AV-BAR). The intervals remain valid when they are inspected after every sample and conclusions are drawn at data-dependent times.

- Manuscript: [`paper/paper.pdf`](paper/paper.pdf) (LaTeX source `paper/main.tex`, figure `paper/fig_width.pdf`)
- Scope and limitations are stated in the manuscript (Sec. V). In short: the advantage over standard BAR intervals appears when the running estimate influences what is concluded or when sampling stops; for width-based stopping alone, standard BAR intervals performed at their nominal level in our tests. The tests use two exactly controllable harmonic-trap models and two public molecular data sets (benzene hydration, Sec. IV E; a TYK2 protein–ligand perturbation, Sec. IV F), on which AV-BAR is considerably wider than BAR for well-overlapping windows. Mixed AV-BAR (Sec. III C, IV G) uses a second statistic built on the Metropolis function and roughly halves this excess, at a cost of up to 8% in width when the work spread is large. On the TYK2 data, where some correlation remains after thinning, mixed AV-BAR gave wrong conclusions in 5.3–7.6% of replicates (BAR 38%), so the guarantee depends on the samples being independent. Version 1.5 adds unequal numbers of forward and reverse values (Sec. III D, IV H), the TYK2 data set, and a full check of the manuscript against the stored results. A further molecular example that is not part of the manuscript (alanine dipeptide in implicit solvent) is in [`examples/alanine_dipeptide/`](examples/alanine_dipeptide/).

## Using the library (`avbar`)

The repository is also a small Python package (NumPy only).

```bash
pip install git+https://github.com/sabakukobo11-droid/anytime-valid-free-energy
```

```python
import avbar

# w_forward[i], w_reverse[i]: work of the i-th forward and reverse switching trajectory
ci = avbar.av_bar(w_forward, w_reverse, alpha=0.05)   # work in kT
print(ci.lower, ci.upper)

ci = avbar.av_bar(w_f_kj, w_r_kj, kT=2.479)            # work in kJ/mol at 298 K

ci = avbar.je(w_forward)                               # forward work only: one-sided upper bound
dF = avbar.bar_estimate(w_forward, w_reverse)          # usual BAR point estimate
```

- With equal numbers, `av_bar` pairs forward and reverse work values in the order given (any pairing that does not depend on the values is valid). With unequal numbers (from package version 0.3.0) the values are grouped into blocks of one value of the scarcer direction and about r values of the other (Sec. III D); `ratio` sets r (default: the ratio of the numbers given). When monitoring a growing data set, fix `ratio` in advance (e.g. the planned number of forward runs per reverse run), so that the grouping does not depend on the data. Values that do not complete a block are not used.
- The interval may be recomputed after every new pair and sampling may stop whenever you like, including when the interval first excludes a threshold of interest; the 1 − α guarantee covers all of these times simultaneously. The price is a wider interval than a fixed-sample BAR interval (about 1.3–1.7 times at 200 pairs in the paper's tests, more when the work spread is small).
- `method="mixed"` (the default from version 0.2.0) combines the BAR (Fermi) statistic with a Metropolis statistic and is much narrower when the work spread is small (well-overlapping states); `method="fermi"` gives the construction of versions ≤ 0.1.1, which is up to 8% narrower when the spread is large.
- The endpoints are computed exactly by bisection (no grid). `avbar.av_bar_path` returns the interval after every `every` pairs.
- Assumptions: equilibrium initial states, independent trajectories, and the Crooks relation for the simulated protocol. For samples taken along one simulation, thinning by the estimated statistical inefficiency may leave some correlation (Sec. IV F). See the manuscript for details and limitations.
- If no ΔF is consistent with the data, the returned interval is empty (`ci.empty` is True, `lower > upper`) and a `RuntimeWarning` is issued. Under the assumptions this happens with probability at most α; an empty set can also indicate correlated trajectories, for example starting points taken too close together along one equilibrium trajectory (see the molecular example).
- Examples: [`examples/quickstart.py`](examples/quickstart.py); molecular dynamics with OpenMM: [`examples/alanine_dipeptide/`](examples/alanine_dipeptide/). Tests (including agreement with the code used for the paper): `python -m unittest discover -s tests`.

## Use of AI

The derivations, simulation code, numerical experiments, and manuscript text were produced with substantial assistance from an AI system (Claude, Anthropic). The author directed the work, decided which results to report, and takes responsibility for the content. All code and data needed to reproduce the results are in this repository.

## Reproducing the results

Requirements: Python 3 with NumPy (Matplotlib for the figure; `d106m`, `d106n_eval`, and `d106q` also need SciPy, pymbar, alchemlyb, and alchemtest). Each script fixes its random seeds, so runs are reproducible on the same NumPy version. Run all commands from the repository root. Code comments are partly in Japanese; the table below describes every script.

| script | what it does | manuscript | command used |
|---|---|---|---|
| `d106_jarzynski_evalue.py` | Stiffening trap k 1→10, τ ∈ {10, 1, 0.1}: Jarzynski e-process (JE) vs. bootstrap EA and BAR, fixed-N and peeking coverage. Earlier JE runs; the JE numbers in the manuscript now come from `d106o_exact.py` | (superseded) | `python code/d106_jarzynski_evalue.py results/d106_results.json` |
| `d106b_high_dissipation.py` | Stiffening trap k 1→100, τ ∈ {0.1, 0.01}. Earlier JE runs, superseded by `d106o_exact.py` | (superseded) | `python code/d106b_high_dissipation.py results/d106b_results.json 100 0.1,0.01` |
| `d106c_dragged_trap.py` | Dragged trap (Gaussian work), dissipation 1, 3, 6 k_BT: JE vs. EA and BAR | Table I (EA rows) | `python code/d106c_dragged_trap.py results/d106c_results.json` |
| `d106e_vs_rhs2026.py` | Comparison with Theorem 3 of Rajaganapathy, Hua & Salapaka, Phys. Rev. E 113, 034135 (2026), with known and data-estimated work ranges | Table III | `python code/d106e_vs_rhs2026.py results/d106e_results.json` |
| `d106f_narrower.py` | AV-BAR (called "B1" in the code) vs. JE ("M0") vs. BAR bootstrap on a grid (the AV-BAR and JE entries of Tables I–III now come from `d106o_exact.py`); also defines the variants of Sec. IV I (`crossed_plugin`, `crossed_theta_mix`), which are run by `d106r_variants.py` | (functions) | `python code/d106f_narrower.py results/d106f_results.json` |
| `d106i_baseline.py` | Fixed-N reference at N = 200: BAR percentile bootstrap (1000 resamples), asymptotic (sandwich) BAR interval, Bonferroni BAR interval; fixed-N and peeking coverage, R = 1000 | Tables I, II | `python code/d106i_baseline.py results/d106i_drag.json 1000 drag_diss1,drag_diss3,drag_diss6` and `python code/d106i_baseline.py results/d106i_stiff.json 1000 stiff_k10_tau1,stiff_k100_tau0.1` |
| `d106h_stopping_v2.py` | Sequential runs to 2000 pairs (inspection every 20 pairs) for AV-BAR, asymptotic BAR, and Bonferroni BAR: width-based stopping with a fixed-size control, and width at every inspection. The BAR and Bonferroni entries of Table IV come from here; its AV-BAR entries and Fig. 1 come from `d106o_exact.py` on the same data streams | Table IV (BAR) | `python code/d106h_stopping_v2.py results/d106h_part1.json 500 drag_diss1,drag_diss6` and `python code/d106h_stopping_v2.py results/d106h_part2.json 500 drag_diss3,stiff_k100_tau0.1` |
| `d106h_smallt.py` | Recomputes AV-BAR widths for t ≤ 400 on the same data with an extended candidate grid (step 0.1 out to ±15). The `d106h` runs used a grid of ±4, which truncated some intervals at t = 20; widths agree with `d106h` for t ≥ 40. Superseded by `d106o_exact.py` | (superseded) | `python code/d106h_smallt.py results/d106h_smallt.json 500` |
| `d106h_figure.py` | Draws the earlier (grid) version of Fig. 1 from the `d106h` and `d106h_smallt` results | (superseded) | `python code/d106h_figure.py paper/fig_width.pdf` |
| `d106j_decision.py` | Threshold decisions: stop when the interval excludes θ; wrong-conclusion rate at θ = ΔF and pairs needed at θ = ΔF ± w/2, ± w (imports `d106h_stopping_v2.py`). The AV-BAR rows of Table V come from `d106j_exact_check.py` | Table V | `python code/d106j_decision.py results/d106j_partA.json 500 drag_diss1,drag_diss6` and `python code/d106j_decision.py results/d106j_partB.json 500 drag_diss3,stiff_k100_tau0.1` |
| `d106k_groupseq.py` | Pocock and O'Brien–Fleming group-sequential boundaries (100 inspections, normal approximation) applied to the asymptotic BAR interval on the same data streams as `d106h` and `d106j`; also checks that plain BAR reproduces those runs exactly | Tables IV, V, Sec. IV B | `python code/d106k_groupseq.py results/d106k_groupseq.json 500` |
| `d106l_rhs_range.py` | Sensitivity of the RHS bound to the assumed work range (mean ± 5, 6, 8 σ) in the dragged trap | Sec. IV C | `python code/d106l_rhs_range.py results/d106l_rhs_range.json` |
| `d106m_benzene.py` | Benzene hydration data from alchemtest (GROMACS, 19 adjacent window pairs, instantaneous-switch work): loads the data, defines blocks, reference values and the decision rule used by `d106n_eval.py`. Its own output (AV-BAR on a grid of step 0.01) is the version 1.3 Table VI and is superseded by `d106n_eval.py` part C | (v1.3 Table VI) | `cd code && python d106m_benzene.py ../results/d106m_benzene.json` |
| `d106n_mixed.py` | Grid implementation of AV-BAR, the Metropolis part, and mixed AV-BAR (used by the tests to check the package) | Sec. III C | (module) |
| `d106n_eval.py` | Mixed AV-BAR with exact endpoints from the package: A synthetic Gaussian work (width ratio, coverage), B coverage with more replicates, C benzene threshold decisions and widths per window pair, D benzene with shuffled samples, E model systems | Tables VI, VIII, Sec. IV E, IV G | `cd code && python d106n_eval.py A E B D C` |
| `d106j_exact_check.py` | Recomputes the AV-BAR entries of Table V without the grid (tests whether θ itself is rejected) on the same data streams as `d106j`, and confirms the streams by reproducing the BAR rows | Table V | `cd code && python d106j_exact_check.py ../results/d106j_exact_check.json` |
| `d106o_exact.py` | Exact endpoints for Tables I–IV and Fig. 1. Part T: AV-BAR and JE at N = 200 (R = 200, five conditions of Tables I–III and three further stiffening-trap conditions), with the asymptotic BAR width. Part H: the `d106h` data streams (same seeds; the stored BAR results are reproduced as a check), AV-BAR at every 20 pairs until the width rule stops, and at t = 20 … 2000 for Fig. 1 | Tables I–IV, Fig. 1, Sec. IV B | `cd code && python d106o_exact.py T` and `python d106o_exact.py H <condition>` for drag_diss1, drag_diss3, drag_diss6, stiff_k100_tau0.1 |
| `d106o_figure.py` | Draws Fig. 1 from the `d106o` part H results | Fig. 1 | `python code/d106o_figure.py paper/fig_width.pdf` |
| `d106p_unequal.py` | Independent implementation of AV-BAR with unequal numbers (blocks, optional shift M), used by the tests to check the package and by `d106p_eval.py` | Sec. III D | (module) |
| `d106p_eval.py` | Unequal numbers: N_R = 100, N_F = 100, 200, 400; blocks vs. truncation to N_R pairs, mixed and Fermi, shift M = ln 4; R = 500 | Table IX, Sec. IV H | `cd code && python d106p_eval.py ../results/d106p_eval.json` |
| `d106r_variants.py` | JE variants that did not help: aGRAPA-type plug-in fractions and tempered e-values vs. fixed-grid mixing, dragged trap, N = 200, R = 100, grid of step 0.01 (replaces the numbers of an earlier 30-replicate run whose script was not kept) | Sec. IV I | `cd code && python d106r_variants.py ../results/d106r_variants.json` |
| `d106q_moredata.py` | Second molecular data set: TYK2 ligand perturbation from alchemtest (AMBER, 22 adjacent window pairs), evaluated exactly as benzene (parts C and D of `d106n_eval.py`); also the scatter of block BAR estimates around the reference (`disp:`) for TYK2 and benzene, and the check of residual correlation (`thin:`: autocorrelation, scatter, and part C after thinning further by 1, 2, 3). The NAMD Tyr→Ala data set was examined and not used (fewer than 200 thinned samples per window pair) | Table VII, Sec. IV F | `cd code && python d106q_moredata.py tyk2 disp:tyk2 disp:benzene thin:tyk2:1 thin:tyk2:2 thin:tyk2:3 thin:benzene:1` (set `PYTHONUTF8=1` on Windows) |

Approximate run times on a 4-core laptop: `d106h` and `d106j` about 45–70 min per condition, `d106i` about 15 min per condition, `d106h_smallt` and `d106k` about 30 min in total, `d106m` 3–14 min, `d106n_eval` about 15 min, `d106j_exact_check` about 25 min, `d106o_exact` part T about 6 min and part H 2–4 min per condition, `d106p_eval` about 45 min, `d106r_variants` about 20 min, `d106q_moredata` about 12 min (plus about 6 min for the `thin:` checks), the others a few minutes to about 20 min per condition.

## Results (`results/`)

`*.json` files are the outputs of the runs reported in the manuscript; `*_log.txt` and `*.log` contain one JSON line per condition.

Key names: `cov` = coverage, `w` = median width, `any` = coverage under peeking. In `d106f`, `b1` = AV-BAR and `m0` = JE. In `d106h` and `d106j`, `av` = AV-BAR, `bar` = asymptotic BAR interval, `bonf` = Bonferroni BAR interval (level α/100); `stop_cov` = coverage at the stopping time, `fixed_cov` = coverage at a fixed size equal to the median BAR stopping size, `cov_all_t` = coverage at every inspection up to 2000 pairs. In `d106j`, `offset` = θ − ΔF and `p_wrong` = fraction of wrong conclusions. In `d106k`, `pocock`/`obf` are the group-sequential intervals, `n_mean_all` = mean number of pairs (capped at 2000), and `bar_check` reproduces the plain BAR result of `d106h`/`d106j` as a check that the data streams are identical. In `d106m`, `offset_delta` = (θ − reference)/δ, `by_window` gives the median widths per window pair, and `pairs` gives the thinned sample sizes, statistical inefficiencies `g_F`/`g_R`, and dissipation. In `d106n_*`, `fermi` = AV-BAR, `mixed` = mixed AV-BAR, `coverage` = coverage at every t (equal to coverage of the final interval, since the intervals are nested), `misses` = replicates in which the true or reference value was excluded. In `d106j_exact_check`, `av_exact` rows replace the `av` rows of `d106j`. In `d106p_eval`, `block`/`trunc` = all values in blocks / first N_R forward values only, `blockMln` = blocks with shift M = ln(N_F/N_R), `_ratio` = median width / median asymptotic BAR width from all values, `_misses` = replicates in which ΔF was excluded at some t. `d106q_<data>_C/_D` have the format of `d106n_C/_D`; `_pairs` lists the thinned window pairs; `_disp` gives `sd_z`, the standard deviation of (block BAR estimate − reference)/(asymptotic standard error), and `sd_expected`, its value for independent samples; `_thin<k>` gives, after thinning further by k, `autocorr` (median and maximum over series at lags 1, 2, 3, 5), `disp`, and part C. In `d106r_variants`, `M0` = fixed-grid mixing (JE), `P1` = aGRAPA-type plug-in fractions, `P2` = tempered e-values with plug-in fractions.

Note on grids: scripts before `d106n` compute AV-BAR endpoints on a ΔF₀ grid of step 0.01. The accepted grid points lie inside the exact interval, so those widths are slightly underestimated and those coverages slightly underestimated (conservative). Where a threshold or reference value coincides with a grid point up to rounding, the grid can count an interval as excluding it when the exact interval does not. All AV-BAR and JE numbers in the manuscript, except the variants of Sec. IV I, therefore come from exact computations (`d106o_exact`, `d106j_exact_check`, `d106n_eval`, `d106p_eval`, `d106q_moredata`).

Note on the BAR reference: the percentile bootstrap with 1000 resamples and the asymptotic interval agree to within 0.004 in coverage and 1% in width (`d106i`). Bootstrap intervals with only 100–200 resamples showed lower and more variable coverage in earlier runs, and those runs are not used.

## Citation

Sabaku Kobo, *Anytime-valid confidence sequences for free-energy differences from nonequilibrium work*, Zenodo (2026), doi:[10.5281/zenodo.25069554](https://doi.org/10.5281/zenodo.25069554). Machine-readable metadata: [`CITATION.cff`](CITATION.cff).

## Licence

Code: MIT licence (see `LICENSE`). Manuscript, figure, and results: CC BY 4.0.

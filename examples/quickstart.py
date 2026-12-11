"""Quick start for avbar.

Simulates forward/reverse work for a dragged harmonic trap (Gaussian work, dF = 0,
mean dissipation 3 kT), monitors the anytime-valid BAR interval every 50 pairs, and
stops as soon as the interval excludes a threshold.  Because the interval is valid
uniformly over time, this data-dependent stopping rule keeps the error rate below alpha.

Run from the repository root:  python examples/quickstart.py
(or after `pip install .`, from anywhere)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import avbar  # noqa: E402

rng = np.random.default_rng(0)
true_dF, diss = 0.0, 3.0
threshold = 0.4          # e.g. "is the free-energy change below 0.4 kT?"

wf, wr = np.empty(0), np.empty(0)
for step in range(40):                     # at most 2000 pairs
    # new batch of 50 forward and 50 reverse switching trajectories
    wf = np.append(wf, rng.normal(true_dF + diss, np.sqrt(2 * diss), 50))
    wr = np.append(wr, rng.normal(-true_dF + diss, np.sqrt(2 * diss), 50))
    ci = avbar.av_bar(wf, wr, alpha=0.05)
    print(f"{ci.n:5d} pairs  BAR {avbar.bar_estimate(wf, wr):+.3f}   "
          f"AV-BAR 95% [{ci.lower:+.3f}, {ci.upper:+.3f}]")
    if ci.upper < threshold:
        print(f"stop: dF < {threshold} with error probability at most 5%")
        break
    if ci.lower > threshold:
        print(f"stop: dF > {threshold} with error probability at most 5%")
        break

"""D106r: the JE variants of Sec. IV I, recomputed with the functions of d106f_narrower.py.

The numbers in earlier versions of the manuscript (30 replicates) came from a script that was not
kept; this script replaces them.  Dragged trap, dissipation 1, 3, 6, N = 200, endpoints on a dF0
grid of step 0.01 (as in d106f).  Compared, for the forward and reverse Jarzynski factors:
  M0  fixed-grid mixing over 25 betting fractions (JE as in the manuscript, here on the grid)
  P1  predictable plug-in fraction of aGRAPA type, c_t = clip(m/(v + m^2), 0, 0.9) from earlier
      values only (d106f.path_plugin)
  P2  P1 applied to tempered e-values exp(-theta (W - dF0)), theta in {1/8, 1/4, 1/2, 1},
      mixed with equal weights (supermartingales for theta <= 1 by Jensen's inequality)
Usage:  cd code && python d106r_variants.py ../results/d106r_variants.json
"""
import json
import sys
import time

import numpy as np

import d106f_narrower as f

R = 100
f.rng = np.random.default_rng(2414)
GRID = np.arange(-15, 15, 0.01)
METHODS = {"M0": f.crossed_fixed, "P1": f.crossed_plugin, "P2": f.crossed_theta_mix}


def main(out_path):
    out = []
    for diss in (1.0, 3.0, 6.0):
        t0 = time.time()
        st = {k: ([], []) for k in METHODS}
        for _ in range(R):
            wf, wr = f.work_drag(diss, f.N), f.work_drag(diss, f.N)
            lf, lr = f.log_ratio(wf, GRID, +1), f.log_ratio(wr, GRID, -1)
            for k, fn in METHODS.items():
                lo, hi = f.interval_from(fn(lf), fn(lr), GRID)
                st[k][0].append(hi - lo)
                st[k][1].append(bool(lo <= 0.0 <= hi))
        row = {"dissipation": diss, "R": R, "N": f.N}
        for k, (w, c) in st.items():
            row[k + "_width_median"] = float(np.nanmedian(w))
            row[k + "_cov"] = float(np.mean(c))
        row["sec"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        out.append(row)
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

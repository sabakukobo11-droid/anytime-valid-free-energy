"""D106p: unequal numbers of forward and reverse work values (Sec. III D / IV H, Table IX).

n_R = 100 reverse values, n_F in {100, 200, 400} forward values, R = 500 replicates per condition.
Compared: the package with blocks (default), the package on the first n_R forward values only
(truncation), for method "mixed" and "fermi"; for n_F = 400 also the block statistic with the shift
M = ln(n_F/n_R) (independent implementation d106p_unequal.py).  Widths are medians relative to the
median asymptotic BAR width from all data; coverage at every t is decided exactly by testing
whether dF is rejected (the intervals are nested).
Conditions: Gaussian work W ~ N(s^2/2, s^2) (dragged trap for s^2/2 = 1, 3, 6), s = 0.3, and the
stiffening trap k 1->10 (tau 1) and k 1->100 (tau 0.1).
Usage:  cd code && python d106p_eval.py ../results/d106p_eval.json
"""
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import avbar  # noqa: E402
import d106h_stopping_v2 as h  # noqa: E402
import d106p_unequal as p  # noqa: E402

R = 500
LVL = np.log(2 / 0.05)
rng = np.random.default_rng(2413)
h.rng = rng


def gauss(s):
    return (lambda n: rng.normal(s * s / 2, s, n)), (lambda n: rng.normal(s * s / 2, s, n)), 0.0


conds = [("gauss s=0.3", *gauss(0.3)), ("drag, 1", *gauss(np.sqrt(2.0))), ("drag, 3", *gauss(np.sqrt(6.0))),
         ("drag, 6", *gauss(np.sqrt(12.0))),
         ("k 1->10, tau 1", lambda n: h.work_stiff(1.0, 10.0, 1.0, n),
          lambda n: h.work_stiff(10.0, 1.0, 1.0, n), 0.5 * np.log(10.0)),
         ("k 1->100, tau 0.1", lambda n: h.work_stiff(1.0, 100.0, 0.1, n),
          lambda n: h.work_stiff(100.0, 1.0, 0.1, n), 0.5 * np.log(100.0))]


def main(out_path):
    out = []
    for name, gf, gr, df in conds:
        for nf in (100, 200, 400):
            t0 = time.time()
            res, bars = {}, []
            for _ in range(R):
                wf, wr = gf(nf), gr(100)
                bars.append(p.bar_asym(wf, wr, np.log(nf / 100))[1])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    for meth in ("mixed", "fermi"):
                        for tag, a, b in (("block", wf, wr), ("trunc", wf[:100], wr)):
                            if tag == "trunc" and nf == 100:
                                continue
                            ci = avbar.av_bar(a, b, method=meth)
                            res.setdefault(f"{tag}_{meth}", []).append((ci.width, ci.contains(df)))
                    if nf == 400:
                        lo, hi, up, dn = p.interval(wf, wr, M=np.log(4.0), method="mixed")
                        res.setdefault("blockMln_mixed", []).append((hi - lo, up(df) < LVL and dn(df) < LVL))
            row = {"cond": name, "dF": float(df), "nF": nf, "nR": 100, "R": R,
                   "bar_width_median": float(np.median(bars))}
            for k, v in res.items():
                w = np.array([a for a, _ in v])
                row[k + "_width_median"] = float(np.nanmedian(w))
                row[k + "_ratio"] = float(np.nanmedian(w)) / row["bar_width_median"]
                row[k + "_misses"] = int(sum(1 for _, c in v if not c))
            row["sec"] = round(time.time() - t0, 1)
            print(json.dumps(row), flush=True)
            out.append(row)
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

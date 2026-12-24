"""Check of Table V (d106j) without the grid (2026-12-24).

d106j evaluated AV-BAR on the grid np.arange(dF-4, dF+4, 0.01), on which the grid point nearest
to dF differs from dF by about 1e-13.  An interval whose end falls on that point was then counted
as excluding theta = dF although the exact interval contains it.  Because each C_t is an interval,
"C_t excludes theta" is equivalent to "theta is rejected by time t", which can be computed
exactly at the single point theta.  This script regenerates the same work streams (same seeds and
order as d106j), computes for each theta the first inspection (every 20 pairs) at which theta is
rejected and on which side, and reports the same quantities as d106j for AV-BAR.  The BAR rows do
not involve the grid; they are recomputed to confirm that the streams are identical.

Usage: python d106j_exact_check.py ../results/d106j_exact_check.json
"""
import json
import sys

import numpy as np

import d106h_stopping_v2 as h
import d106j_decision as j

NMAX = h.NMAX
LOOK = h.LOOK


def first_rejection(wf, wr, theta):
    """(decision, pairs): decision -1 if theta is rejected from above (dF < theta), +1 from below,
    0 if never rejected within NMAX; pairs = inspection at which the decision is made."""
    d = h.fermi(wf - theta) - h.fermi(wr + theta)
    best = (0, NMAX)
    for s, dec in ((1.0, -1), (-1.0, 1)):
        c = np.cumsum(np.log1p(s * h.C_GRID[:, None] * d[None, :]), axis=1)
        top = c.max(axis=0)
        mix = top + np.log(np.mean(np.exp(c - top), axis=0))
        hit = np.flatnonzero(mix >= h.LEVEL)
        if hit.size:
            look = (hit[0] // LOOK + 1) * LOOK
            if best[0] == 0 or look < best[1]:
                best = (dec, look)
    return best


def run(name, gen_f, gen_r, df, w, R):
    h.rng = np.random.default_rng([1070, sum(map(ord, name))])   # as in d106j.run
    offs = (0.0, -w, -w / 2, w / 2, w)
    dec = {o: np.zeros(R, int) for o in offs}
    n = {o: np.zeros(R) for o in offs}
    bar_wrong0 = 0
    for r in range(R):
        wf = gen_f(NMAX)
        wr = gen_r(NMAX)
        for o in offs:
            dec[o][r], n[o][r] = first_rejection(wf, wr, df + o)
        est, se = h.bar_path(wf, wr)
        d0, _ = j.decide((est - h.Z95 * se)[None, :], (est + h.Z95 * se)[None, :], df)
        bar_wrong0 += int(d0[0] != 0)
    rows = []
    for o in offs:
        if o == 0:
            wrong = dec[o] != 0
            correct = np.zeros(R, bool)
        else:
            truth = 1 if o < 0 else -1
            wrong = dec[o] == -truth
            correct = dec[o] == truth
        rows.append({"offset": o, "method": "av_exact", "p_correct": float(correct.mean()),
                     "p_wrong": float(wrong.mean()), "n_wrong": int(wrong.sum()),
                     "p_none": float((dec[o] == 0).mean()), "n_mean_all": float(n[o].mean())})
    return {"cond": name, "R": R, "bar_p_wrong_theta0": bar_wrong0 / R, "rows": rows}


if __name__ == "__main__":
    out = []
    for name, gen_f, gen_r, df, w in h.conditions():
        res = run(name, gen_f, gen_r, df, w, 500)
        print(json.dumps(res), flush=True)
        out.append(res)
    with open(sys.argv[1] if len(sys.argv) > 1 else "../results/d106j_exact_check.json", "w") as fp:
        json.dump(out, fp, indent=1)

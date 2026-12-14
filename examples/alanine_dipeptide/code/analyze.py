# -*- coding: utf-8 -*-
"""Analysis of the alanine-dipeptide data (results_dt2fs/ or results_dt1fs/): reference dF, AV-BAR vs BAR, independence check.

usage: python analyze2.py [results_dir] [rep_size]
Pair order: cycle-major, then copy (all pairs of one cycle are mutually independent).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as A  # noqa: E402
from ala2 import restraint_energy  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results_dt2fs")
REP = int(sys.argv[2]) if len(sys.argv) > 2 else 200
BLOCK = int(os.environ.get("BLOCK", 2000))   # samples per bootstrap block (200 ps)
B = int(os.environ.get("NBOOT", 1000))
SYSTEMS = {"easy": (-150, -70), "hard": (-70, 60)}
Z95 = A.Z95
rng = np.random.default_rng(20261214)
avbar = A.avbar


def reference(a, b):
    degs = list(range(a, b + 1, 10))
    data = [np.load(os.path.join(RES, "ref_w%+04d.npy" % d)).astype(float) for d in degs]  # copies x samples
    cen = [math.radians(d) for d in degs]

    def blocks(x):
        nb = x.shape[1] // BLOCK
        return x[:, : nb * BLOCK].reshape(x.shape[0] * nb, BLOCK)   # (copies*nb, BLOCK)

    bl = [blocks(x) for x in data]

    def chain(samples):
        tot = 0.0
        for k in range(len(samples) - 1):
            p0, p1 = samples[k], samples[k + 1]
            uf = restraint_energy(p0, cen[k + 1]) - restraint_energy(p0, cen[k])
            ur = restraint_energy(p1, cen[k]) - restraint_energy(p1, cen[k + 1])
            tot += A.bar_pair(uf, ur)
        return tot

    est = chain([x.ravel() for x in data])
    boots = []
    for _ in range(B):
        boots.append(chain([x[rng.integers(0, x.shape[0], x.shape[0])].ravel() for x in bl]))
    # per-copy estimates as a cross-check of the error (copies are independent)
    ncop = data[0].shape[0]
    per_copy = [chain([x[c] for x in data]) for c in range(ncop)]
    return est, float(np.std(boots)), per_copy


def load(name):
    rows = [l.strip().split(",") for l in open(os.path.join(RES, "work.csv")) if l.startswith(name + ",")]
    cyc = np.array([int(r[1]) for r in rows])
    cop = np.array([int(r[2]) for r in rows])
    wf = np.array([float(r[3]) for r in rows])
    wr = np.array([float(r[4]) for r in rows])
    o = np.lexsort((cop, cyc))
    return cyc[o], cop[o], wf[o], wr[o]


def lag1(cyc, cop, w):
    """Mean over copies of the lag-1 (one cycle = 100 ps) autocorrelation of each copy's series."""
    r = []
    for c in np.unique(cop):
        x = w[cop == c][np.argsort(cyc[cop == c])]
        x = x - x.mean()
        if x.size > 3 and x.var() > 0:
            r.append(np.mean(x[:-1] * x[1:]) / x.var())
    return float(np.mean(r)), float(np.std(r) / math.sqrt(len(r)))


def analyse(name):
    a, b = SYSTEMS[name]
    ref, ref_se, per_copy = reference(a, b)
    cyc, cop, wf, wr = load(name)
    n = wf.size
    out = {"system": name, "ref_dF_kT": ref, "ref_se_kT": ref_se,
           "ref_per_copy": per_copy, "ref_per_copy_se": float(np.std(per_copy) / math.sqrt(len(per_copy))),
           "pairs": int(n),
           "W_F": {"mean": float(wf.mean()), "sd": float(wf.std()), "skew": A.skew(wf)},
           "W_R": {"mean": float(wr.mean()), "sd": float(wr.std()), "skew": A.skew(wr)},
           "lag1_F": lag1(cyc, cop, wf), "lag1_R": lag1(cyc, cop, wr)}
    d_all, se_all = A.bar_sandwich(wf, wr)
    out["bar_all"] = {"dF": d_all, "se": se_all, "z_vs_ref": (d_all - ref) / math.hypot(se_all, ref_se)}
    iv = avbar.av_bar(wf, wr)
    out["avbar_all"] = [iv.lower, iv.upper]

    nl = min(2000, n)
    ts = list(range(20, nl + 1, 20))
    path = avbar.av_bar_path(wf[:nl], wr[:nl], every=20)
    seq = []
    for t, p in zip(ts, path):
        d, se = A.bar_sandwich(wf[:t], wr[:t])
        seq.append({"t": t, "av": [p.lower, p.upper], "bar": [d - Z95 * se, d + Z95 * se]})
    out["long"] = seq
    out["long_av_contains_ref_all_t"] = bool(all(s["av"][0] <= ref <= s["av"][1] for s in seq))
    out["long_bar_misses_ref_at_some_t"] = bool(any(not (s["bar"][0] <= ref <= s["bar"][1]) for s in seq))

    reps = []
    looks = [REP * j // 10 for j in range(1, 11)]
    for r in range(n // REP):
        f, w = wf[r * REP:(r + 1) * REP], wr[r * REP:(r + 1) * REP]
        p = avbar.av_bar(f, w)
        d, se = A.bar_sandwich(f, w)
        miss = False
        for t in looks:
            dt_, st_ = A.bar_sandwich(f[:t], w[:t])
            miss |= abs(dt_ - ref) > Z95 * st_
        reps.append({"av": [p.lower, p.upper], "bar": [d - Z95 * se, d + Z95 * se],
                     "av_hit": bool(p.lower <= ref <= p.upper), "bar_hit": bool(abs(d - ref) <= Z95 * se),
                     "bar_peek_miss": bool(miss), "width_ratio": p.width / (2 * Z95 * se)})
    wr_ = [x["width_ratio"] for x in reps]
    out["replicates"] = {"size": REP, "count": len(reps),
                         "avbar_hits": sum(x["av_hit"] for x in reps),
                         "bar_hits": sum(x["bar_hit"] for x in reps),
                         "bar_peek_misses": sum(x["bar_peek_miss"] for x in reps),
                         "width_ratio_mean": float(np.mean(wr_)), "width_ratio_range": [min(wr_), max(wr_)],
                         "detail": reps}
    json.dump(out, open(os.path.join(RES, "summary_%s.json" % name), "w"), indent=1)
    r = out["replicates"]
    print("[%s] ref dF = %.3f +- %.3f kT (block bootstrap); per-copy spread -> +- %.3f"
          % (name, ref, ref_se, out["ref_per_copy_se"]))
    print("   W_F mean %.2f sd %.2f skew %.2f | W_R mean %.2f sd %.2f skew %.2f"
          % (wf.mean(), wf.std(), A.skew(wf), wr.mean(), wr.std(), A.skew(wr)))
    print("   lag-1 (100 ps) autocorrelation per copy: F %.3f +- %.3f, R %.3f +- %.3f"
          % (*out["lag1_F"], *out["lag1_R"]))
    print("   BAR all %d pairs: %.3f +- %.3f (z vs ref %.2f); AV-BAR all: [%.3f, %.3f]"
          % (n, d_all, se_all, out["bar_all"]["z_vs_ref"], iv.lower, iv.upper))
    print("   long sequence (<=2000): AV-BAR contains ref at every t: %s; BAR misses at some t: %s"
          % (out["long_av_contains_ref_all_t"], out["long_bar_misses_ref_at_some_t"]))
    print("   replicates %d x %d: AV-BAR hits %d, BAR hits %d, BAR miss within 10 looks %d, width ratio %.2f (%.2f-%.2f)"
          % (r["count"], REP, r["avbar_hits"], r["bar_hits"], r["bar_peek_misses"], r["width_ratio_mean"],
             *r["width_ratio_range"]))
    return out


if __name__ == "__main__":
    A.RES = RES
    only = os.environ.get("ONLY")
    sums = [analyse(s) for s in SYSTEMS if not only or s == only]
    A.figure(sums)

"""D106o: Tables I-IV and Fig. 1 with exact AV-BAR (and JE) endpoints.

Earlier scripts computed the endpoints on a grid of step 0.01 (see Sec. IV A).  Here:
  T  Tables I-III (and the three further stiffening-trap conditions of Sec. IV B): AV-BAR and JE
     at N = 200 with the package (exact endpoints), R = 200 per condition, fresh seeds.
  H  Table IV and Fig. 1: the same data streams as d106h_stopping_v2.py (same seeds), exact AV-BAR
     endpoints at every 20 pairs until the width rule stops, and at t in FIG_T (Fig. 1) up to 2000;
     coverage at every t equals coverage at t = 2000 because the intervals are nested.  Because the intervals are nested in t, the
     lower end at the next inspection is either unchanged (if it is still accepted) or found by
     bisection between the old end and an accepted point; the same holds for the upper end.
     The streams are checked by reproducing the stored BAR results of d106h.
Usage:  python d106o_exact.py T   |   python d106o_exact.py H <condition>
Results: ../results/d106o_T.json, ../results/d106o_H_<condition>.json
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

RES = os.path.join(HERE, "..", "results")
C = avbar.DEFAULT_BETS[:, None]
LEVEL = np.log(2 / 0.05)
TOL = 1e-4          # endpoint precision for widths; coverage is decided exactly by point tests
FIG_T = (20, 40, 60, 100, 140, 200, 300, 400, 600, 800, 1000, 1400, 2000)


def side_max(wf, wr, x, sgn):
    """max over s <= t of log of the mixture wealth (Fermi statistic) at candidate x."""
    d = h.fermi(wf - x) - h.fermi(wr + x)
    cum = np.cumsum(np.log1p(sgn * C * d[None, :]), axis=1)
    top = cum.max(axis=0)
    return float((top + np.log(np.mean(np.exp(cum - top), axis=0))).max())


def fast_bar_path(wf, wr, every=20):
    """Same as d106h_stopping_v2.bar_path (estimate and sandwich s.e. every 20 pairs), with the
    estimating equation solved by Brent's method in a bracket around the previous estimate."""
    from scipy.optimize import brentq
    ns = np.arange(every, len(wf) + 1, every)
    est = np.empty(len(ns))
    se = np.empty(len(ns))
    x = 0.0
    for k, n in enumerate(ns):
        a_, b_ = wf[:n], wr[:n]
        g = lambda y: (h.fermi(a_ - y) - h.fermi(b_ + y)).sum()   # noqa: E731, increasing in y
        lo_, hi_, d = x - 0.5, x + 0.5, 0.5
        while g(lo_) > 0 and d < 64:
            d *= 2
            lo_ = x - d
        d = 0.5
        while g(hi_) < 0 and d < 64:
            d *= 2
            hi_ = x + d
        lo_, hi_ = max(lo_, -30.0), min(hi_, 30.0)
        x = brentq(g, lo_, hi_, xtol=1e-14, rtol=1e-15)
        est[k] = x
        a = h.fermi(a_ - x)
        b = h.fermi(b_ + x)
        deriv = np.mean(a * (1 - a)) + np.mean(b * (1 - b))
        se[k] = np.sqrt((a.var() + b.var()) / n) / deriv
    return est, se


def bisect(f, rej, acc):
    """f(rej) >= LEVEL, f(acc) < LEVEL; returns a point within TOL of the boundary on the accepted side."""
    while abs(acc - rej) > TOL:
        m = 0.5 * (rej + acc)
        if f(m) >= LEVEL:
            rej = m
        else:
            acc = m
    return acc


def move_end(f, old, direction, limit):
    """End at the new inspection, given the old end (accepted before). direction=+1 for the lower end
    (moves up), -1 for the upper end (moves down)."""
    if f(old) < LEVEL:
        return old
    step = 1e-3
    while True:
        x = old + direction * step
        if f(x) < LEVEL:
            return bisect(f, old, x)
        if step > limit:
            return None            # nothing accepted within the search range
        step *= 2.0


def exact_path(wf, wr, looks):
    """Exact AV-BAR intervals at the given increasing numbers of pairs."""
    out = []
    lo = hi = None
    for t in looks:
        a, b = wf[:t], wr[:t]
        if lo is None or not np.isfinite(lo) or not np.isfinite(hi):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ci = avbar.av_bar(a, b, method="fermi")
            lo, hi = ci.lower, ci.upper
            if lo > hi:
                out.append((np.nan, np.nan))
                lo = hi = None
                continue
        else:
            span = max(hi - lo, 1.0) * 4
            nlo = move_end(lambda x: side_max(a, b, x, -1.0), lo, +1, span)
            nhi = move_end(lambda x: side_max(a, b, x, +1.0), hi, -1, span)
            if nlo is None or nhi is None or nlo > nhi:
                out.append((np.nan, np.nan))
                lo = hi = None
                continue
            lo, hi = nlo, nhi
        out.append((lo, hi))
    return np.array(out)


def part_t():
    rng = np.random.default_rng(1071)
    h.rng = rng
    conds = [("drag, 1", lambda n: h.work_drag(1.0, n), lambda n: h.work_drag(1.0, n), 0.0),
             ("drag, 3", lambda n: h.work_drag(3.0, n), lambda n: h.work_drag(3.0, n), 0.0),
             ("drag, 6", lambda n: h.work_drag(6.0, n), lambda n: h.work_drag(6.0, n), 0.0)]
    for k1, tau in ((10.0, 1.0), (100.0, 0.1), (10.0, 10.0), (10.0, 0.1), (100.0, 0.01)):
        conds.append((f"k 1->{k1:g}, tau {tau:g}",
                      lambda n, k1=k1, tau=tau: h.work_stiff(1.0, k1, tau, n),
                      lambda n, k1=k1, tau=tau: h.work_stiff(k1, 1.0, tau, n), 0.5 * np.log(k1)))
    out = []
    for name, gf, gr, df in conds:
        t0 = time.time()
        acc = {"av": [], "je": []}
        cov = {"av": 0, "je": 0}
        barw = []
        for _ in range(200):
            wf, wr = gf(200), gr(200)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                cis = {"av": avbar.av_bar(wf, wr, method="fermi"), "je": avbar.je(wf, wr)}
            for k, ci in cis.items():
                acc[k].append(np.nan if ci.empty else ci.width)
                cov[k] += int(ci.contains(df))
            h.NMAX = 200
            est, se = h.bar_path(wf, wr)
            barw.append(2 * h.Z95 * se[-1])
        row = {"cond": name, "dF": float(df), "R": 200, "bar_asym_width_median": float(np.median(barw))}
        for k in acc:
            row[k + "_width_median"] = float(np.nanmedian(acc[k]))
            row[k + "_coverage"] = cov[k] / 200
        row["sec"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        out.append(row)
    return out


def part_h(name, R=500):
    cond = [c for c in h.conditions() if c[0] == name][0]
    _, gen_f, gen_r, df, target = cond
    h.rng = np.random.default_rng([1068, sum(map(ord, name))])   # as in d106h_stopping_v2.run
    h.NMAX = 2000
    ns = np.arange(20, 2001, 20)
    stop_n = np.empty(R)
    stop_cov = np.empty(R, bool)
    hit = np.empty(R, bool)
    cov_all = np.empty(R, bool)
    fig_w = np.empty((R, len(FIG_T)))
    est = np.empty((R, len(ns)))
    se = np.empty((R, len(ns)))
    t0 = time.time()
    for r in range(R):
        wf = gen_f(2000)
        wr = gen_r(2000)
        est[r], se[r] = fast_bar_path(wf, wr)
        # width rule: inspections every 20 pairs until the width is below the target
        looks, ends = [], []
        lo = hi = None
        for t in ns:
            p = exact_path(wf[:t], wr[:t], [t]) if lo is None else None
            if p is None:
                a, b = wf[:t], wr[:t]
                span = max(hi - lo, 1.0) * 4
                nlo = move_end(lambda x: side_max(a, b, x, -1.0), lo, +1, span)
                nhi = move_end(lambda x: side_max(a, b, x, +1.0), hi, -1, span)
                p = np.array([(nlo, nhi)]) if (nlo is not None and nhi is not None and nlo <= nhi) else np.array([(np.nan, np.nan)])
            lo, hi = p[0]
            if not np.isfinite(lo) or not np.isfinite(hi):
                lo = hi = None
            looks.append(t)
            ends.append(p[0])
            if lo is not None and hi - lo < target:
                break
        k = len(looks) - 1
        l_, h_ = ends[k]
        stop_n[r] = looks[k]
        hit[r] = bool(np.isfinite(l_) and h_ - l_ < target)
        a, b = wf[:looks[k]], wr[:looks[k]]
        stop_cov[r] = side_max(a, b, df, 1.0) < LEVEL and side_max(a, b, df, -1.0) < LEVEL
        fp = exact_path(wf, wr, FIG_T)
        fig_w[r] = fp[:, 1] - fp[:, 0]
        cov_all[r] = side_max(wf, wr, df, 1.0) < LEVEL and side_max(wf, wr, df, -1.0) < LEVEL
        if r % 50 == 0:
            print(name, r, round(time.time() - t0), flush=True)
    bw = 2 * h.Z95 * se
    kb = np.array([h.first_hit(bw[r], target) for r in range(R)])
    bar_cov = ((est - h.Z95 * se <= df) & (df <= est + h.Z95 * se))[np.arange(R), kb]
    fig_idx = [int(t // 20) - 1 for t in FIG_T]
    res = {"cond": name, "dF": float(df), "target": target, "R": R,
           "av_stop_cov": float(stop_cov.mean()), "av_stop_n_median": float(np.median(stop_n)),
           "av_stop_n_mean": float(np.mean(stop_n)), "av_hit": float(hit.mean()),
           "av_cov_all_t": float(cov_all.mean()),
           "fig_t": list(FIG_T),
           "av_width_median_at_fig_t": [float(np.nanmedian(fig_w[:, j])) for j in range(len(FIG_T))],
           "bar_width_median_at_fig_t": [float(np.median(bw[:, j])) for j in fig_idx],
           "check_bar_stop_cov": float(bar_cov.mean()), "check_bar_stop_n_mean": float(np.mean(ns[kb])),
           "sec": round(time.time() - t0, 1)}
    print(json.dumps({k_: v for k_, v in res.items() if not isinstance(v, list)}), flush=True)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "T":
        res = part_t()
        path = os.path.join(RES, "d106o_T.json")
    else:
        res = part_h(sys.argv[2])
        path = os.path.join(RES, f"d106o_H_{sys.argv[2]}.json")
    with open(path, "w") as fp:
        json.dump(res, fp, indent=1)

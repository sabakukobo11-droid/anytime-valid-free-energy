"""D106n: evaluation of the mixed AV-BAR (Sec. III C, Sec. IV E, IV G, Tables VI, VIII).

All AV-BAR intervals are computed with the package (src/avbar, exact endpoints by bisection),
for method="fermi" (versions <= 1.3) and method="mixed" (default from 1.4).  Intervals are
nested in t (running maximum of the wealth), so "the true value is inside at every look" is
equivalent to "inside the final interval".

Parts (run one or several):  python d106n_eval.py A B C D E
  A  synthetic Gaussian work (Crooks exact, dF = 0): width ratio to fixed-N BAR and coverage,
     work s.d. 0.1-2, N = 200 and 400, 100 replicates
  B  coverage with more replicates
  C  benzene hydration (same data, blocks, reference and decision rule as d106m_benzene.py)
  D  benzene: misses at theta = reference with the time order kept and with the samples of
     each window shuffled (5 shuffles), and each miss's distance from the reference
  E  model systems of Sec. IV (dragged trap, dissipation 1, 3, 6; stiffening trap k = 100,
     tau = 0.1): width ratio and coverage, N = 200, 100 replicates
Results: ../results/d106n_<part>.json
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import avbar  # noqa: E402
import d106h_stopping_v2 as h  # noqa: E402

RES = os.path.join(HERE, "..", "results")
METHODS = ("fermi", "mixed")
LOOK = 20


def gauss(rng, sig, n):
    # Crooks-consistent Gaussian work with dF = 0: mean sig^2/2, s.d. sig (both directions)
    return rng.normal(sig ** 2 / 2, sig, n)


def final(wf, wr, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # empty sets are counted, not warned
        return avbar.av_bar(wf, wr, method=method)


def path(wf, wr, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return avbar.av_bar_path(wf, wr, every=LOOK, method=method)


def bar_width(wf, wr):
    h.NMAX = len(wf)
    est, se = h.bar_path(wf, wr)
    return 2 * h.Z95 * se[-1]


def width_cov_rows(draw, conds, R, truth):
    out = []
    for label, args in conds:
        w = {k: [] for k in METHODS}
        cov = {k: 0 for k in METHODS}
        bw = []
        for _ in range(R):
            wf, wr = draw(*args)
            for k in METHODS:
                ci = final(wf, wr, k)
                w[k].append(np.nan if ci.empty else ci.width)
                cov[k] += int(ci.contains(truth(*args)))
            bw.append(bar_width(wf, wr))
        row = {**label, "R": R, "bar_width_median": float(np.median(bw))}
        for k in METHODS:
            row[k] = {"width_ratio_median": float(np.nanmedian(w[k]) / np.median(bw)),
                      "coverage": cov[k] / R}
        print(json.dumps(row), flush=True)
        out.append(row)
    return out


def part_a():
    rng = np.random.default_rng(4)
    conds = [({"N": N, "sigma": s}, (s, N)) for N in (200, 400) for s in (0.1, 0.16, 0.3, 0.6, 1.0, 2.0)]
    return width_cov_rows(lambda s, N: (gauss(rng, s, N), gauss(rng, s, N)), conds, 100, lambda s, N: 0.0)


def part_b():
    rng = np.random.default_rng(6)
    out = []
    for s, N, R in ((1.0, 200, 2000), (0.16, 200, 1000), (0.3, 400, 1000), (2.0, 400, 1000)):
        miss = {k: 0 for k in METHODS}
        for _ in range(R):
            wf, wr = gauss(rng, s, N), gauss(rng, s, N)
            for k in METHODS:
                miss[k] += int(not final(wf, wr, k).contains(0.0))
        row = {"sigma": s, "N": N, "R": R, "misses": miss}
        print(json.dumps(row), flush=True)
        out.append(row)
    return out


def part_e():
    out = []
    for j, (name, gen_f, gen_r, df, target) in enumerate(h.conditions()):
        h.rng = np.random.default_rng([2024, j])      # the work generators draw from h.rng
        out += width_cov_rows(lambda gf=gen_f, gr=gen_r: (gf(200), gr(200)),
                              [({"system": name, "N": 200}, ())], 100, lambda df=df: df)
    return out


def blocks(pairs, L, seed=None):
    import d106m_benzene as m
    rng = np.random.default_rng(seed) if seed is not None else None
    for name, wf, wr, gf, gr in pairs:
        n = min(len(wf), len(wr))
        sd_wf = float(np.std(wf))          # as in d106m_benzene.py (all samples of the window)
        wf, wr = wf[:n].copy(), wr[:n].copy()
        if rng is not None:
            wf, wr = rng.permutation(wf), rng.permutation(wr)
        for j in range(n // L):
            s = slice(j * L, (j + 1) * L)
            keep = np.r_[0:j * L, (j + 1) * L:n]
            yield name, sd_wf, m.bar_point(wf[keep], wr[keep]), wf[s], wr[s]


def part_c(pairs):
    import d106m_benzene as m
    out = []
    for L in (200, 400):
        h.NMAX = L
        K = L // LOOK
        zb = norm.ppf(1 - 0.025 / K)
        names, sds, ref, est, se = [], [], [], [], []
        lo = {k: [] for k in METHODS}
        hi = {k: [] for k in METHODS}
        for name, sd, r, wf, wr in blocks(pairs, L):
            names.append(name)
            sds.append(sd)
            ref.append(r)
            e, s_ = h.bar_path(wf, wr)
            est.append(e)
            se.append(s_)
            for k in METHODS:
                p = path(wf, wr, k)
                lo[k].append([np.nan if c.empty else c.lower for c in p])
                hi[k].append([np.nan if c.empty else c.upper for c in p])
        names = np.array(names)
        ref = np.array(ref)
        est = np.array(est)
        se = np.array(se)
        R = len(ref)
        meth = {k: (np.array(lo[k]), np.array(hi[k])) for k in METHODS}
        meth["BAR"] = (est - h.Z95 * se, est + h.Z95 * se)
        meth["Bonferroni"] = (est - zb * se, est + zb * se)
        barw = 2 * h.Z95 * se[:, -1]
        delta = np.empty(R)
        for nm in set(names):
            delta[names == nm] = np.median(h.Z95 * se[names == nm, -1])
        res = {"L": L, "R": R, "width_ratio_median": {}, "coverage_fixedN": {}, "by_window": [], "rows": []}
        for k in METHODS:
            l_, h_ = meth[k]
            res["width_ratio_median"][k] = float(np.nanmedian((h_[:, -1] - l_[:, -1]) / barw))
        for k, (l_, h_) in meth.items():
            res["coverage_fixedN"][k] = float(((l_[:, -1] <= ref) & (ref <= h_[:, -1])).mean())
        sd = dict(zip(names, sds))
        for nm in sorted(set(names), key=lambda x: sd[x]):
            sel = names == nm
            row = {"pair": str(nm), "sd_WF": sd[nm], "blocks": int(sel.sum()),
                   "bar_width_median": float(np.median(barw[sel]))}
            for k in METHODS:
                l_, h_ = meth[k]
                row[k + "_width_median"] = float(np.nanmedian((h_[:, -1] - l_[:, -1])[sel]))
                row[k + "_ratio_median"] = float(np.nanmedian(((h_[:, -1] - l_[:, -1]) / barw)[sel]))
            res["by_window"].append(row)
        for mult in (0.0, -1.0, 1.0, -2.0, 2.0):
            theta = ref + mult * delta
            for k, (l_, h_) in meth.items():
                dec, nn = m.decide(l_, h_, theta)
                if mult == 0:
                    wrong = dec != 0
                    correct = np.zeros(R, bool)
                else:
                    truth = 1 if mult < 0 else -1
                    wrong = dec == -truth
                    correct = dec == truth
                row = {"offset_delta": mult, "method": k, "n_wrong": int(wrong.sum()), "p_wrong": float(wrong.mean()),
                       "p_correct": float(correct.mean()), "p_none": float((dec == 0).mean()),
                       "n_mean_all": float(nn.mean())}
                res["rows"].append(row)
                print(json.dumps({"L": L, **row}), flush=True)
        out.append(res)
    return out


def part_d(pairs):
    out = []
    for L in (200, 400):
        h.NMAX = L
        for seed in (None, 1, 2, 3, 4, 5):
            row = {"L": L, "order": "time" if seed is None else f"shuffle{seed}", "detail": []}
            miss = {k: 0 for k in METHODS}
            miss["BAR"] = 0
            R = 0
            for name, sd, r, wf, wr in blocks(pairs, L, seed):
                R += 1
                e, s_ = h.bar_path(wf, wr)
                miss["BAR"] += int(bool(((e - h.Z95 * s_ > r) | (e + h.Z95 * s_ < r)).any()))
                for k in METHODS:
                    ci = final(wf, wr, k)
                    if not ci.contains(r):
                        miss[k] += 1
                        if k == "mixed":
                            row["detail"].append({"pair": name, "width": float(ci.width),
                                                  "distance": float(max(ci.lower - r, r - ci.upper))})
            row["R"] = R
            row["misses"] = miss
            print(json.dumps({k: v for k, v in row.items() if k != "detail"}), flush=True)
            out.append(row)
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C", "D", "E"]
    pairs = None
    for part in parts:
        t0 = time.time()
        if part in ("C", "D") and pairs is None:
            import d106m_benzene as m
            pairs = m.load_pairs()
        fn = {"A": part_a, "B": part_b, "E": part_e}.get(part)
        res = fn() if fn else (part_c(pairs) if part == "C" else part_d(pairs))
        with open(os.path.join(RES, f"d106n_{part}.json"), "w") as fp:
            json.dump({"part": part, "sec": round(time.time() - t0, 1), "results": res}, fp, indent=1)
        print("done", part, round(time.time() - t0, 1), flush=True)

"""D106q (Sec. IV F, Table VII): further public molecular data from alchemtest, evaluated exactly as benzene
(Sec. IV E): parts C and D of d106n_eval.py, with the same blocks, leave-one-block-out reference,
decision rule and decorrelation (pymbar statistical inefficiency).  Only the loading is new.

Data sets
  tyk2   AMBER, TYK2 ligand ejm_47 -> ejm_31 (complex and solvated legs, 12 windows each, 5 ns,
         all-state energies), alchemtest.amber.load_tyk2_example
  tyr2ala NAMD, Tyr -> Ala in the Ala-Tyr-Ala tripeptide in water (20 windows; the forward leg
         samples lambda_i and records lambda_{i+1}, the backward leg samples lambda_{i+1} and
         records lambda_i), alchemtest.namd.load_tyr2ala.  Loaded and examined only: after thinning
         (statistical inefficiency 6-100) no window pair has 200 samples in both directions, so it
         is not evaluated (the stop line fixed before the run).
  benzene the data of d106m_benzene.py (only for the dispersion check)
Work for adjacent states (a, b): W_F = u_b - u_a on samples at a, W_R = u_a - u_b on samples at b,
in kT at the data set's temperature (300 K for both).  Instantaneous switching, so Crooks holds
exactly.
Usage:  cd code && PYTHONUTF8=1 python d106q_moredata.py tyk2 disp:tyk2 disp:benzene
            thin:tyk2:1 thin:tyk2:2 thin:tyk2:3 thin:benzene:1
Results: ../results/d106q_tyk2_{pairs,C,D}.json, ../results/d106q_{tyk2,benzene}_disp.json, ../results/d106q_<data>_thin<k>.json
"""
import json
import logging
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

import d106n_eval as ev

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")


def pairs_from_unk(frames, prefix):
    """frames: list of u_nk tables (rows = samples, columns = evaluated states, last index level =
    sampled state).  Returns (name, W_F, W_R, g_F, g_R) for each adjacent pair of states, after
    thinning each series by its statistical inefficiency (time order kept)."""
    from pymbar import timeseries
    u = pd.concat(frames)
    states = sorted(u.columns)
    lev = u.index.names[-1]
    samp = u.index.get_level_values(lev)
    out = []
    for i in range(len(states) - 1):
        a, b = states[i], states[i + 1]
        fa = u[(samp == a)][[a, b]].dropna()
        fb = u[(samp == b)][[a, b]].dropna()
        wf = (fa[b] - fa[a]).to_numpy()
        wr = (fb[a] - fb[b]).to_numpy()
        gf = int(np.ceil(timeseries.statistical_inefficiency(wf)))
        gr = int(np.ceil(timeseries.statistical_inefficiency(wr)))
        out.append((f"{prefix}{i}", wf[::gf], wr[::gr], gf, gr))
    return out


def load(name):
    if name == "tyk2":
        from alchemtest.amber import load_tyk2_example
        from alchemlyb.parsing.amber import extract_u_nk
        d = load_tyk2_example().data
        return sum((pairs_from_unk([extract_u_nk(f, T=300.0) for f in d[leg]], leg[0])
                    for leg in ("complex", "solvated")), [])
    if name == "tyr2ala":
        from alchemtest.namd import load_tyr2ala
        from alchemlyb.parsing.namd import extract_u_nk
        d = load_tyr2ala().data
        return pairs_from_unk([extract_u_nk(d[leg][0], T=300.0) for leg in ("forward", "backward")], "y")
    if name == "benzene":
        import d106m_benzene as m
        return m.load_pairs()
    raise ValueError(name)


def dispersion(pairs):
    """Spread of the block BAR estimate around the leave-one-block-out reference, in units of the
    block's asymptotic BAR standard error.  For independent samples its s.d. is about
    sqrt(1 + L/(n-L)) (the reference has its own error); a larger value indicates correlation
    left after thinning."""
    import d106h_stopping_v2 as h
    import d106m_benzene as m
    out = []
    for L in (200, 400):
        h.NMAX = L
        z, extra = [], []
        for name, wf, wr, gf, gr in pairs:
            n = min(len(wf), len(wr))
            for j in range(n // L):
                s = slice(j * L, (j + 1) * L)
                keep = np.r_[0:j * L, (j + 1) * L:n]
                e, se = h.bar_path(wf[s], wr[s])
                z.append((e[-1] - m.bar_point(wf[keep], wr[keep])) / se[-1])
                extra.append(L / (n - L))
        z = np.array(z)
        out.append({"L": L, "R": len(z), "sd_z": float(z.std()), "sd_expected": float(np.sqrt(1 + np.mean(extra))),
                    "abs_z_gt_1.96": int((abs(z) > 1.96).sum())})
        print(json.dumps(out[-1]), flush=True)
    return out


def autocorr(pairs, lags=(1, 2, 3, 5)):
    """median (over window pairs and directions) and maximum of the autocorrelation of the thinned
    work series at the given lags"""
    out = {}
    for k in lags:
        r = []
        for _, wf, wr, _, _ in pairs:
            for w in (wf, wr):
                x = w - w.mean()
                if x.std() > 0 and len(x) > k + 10:
                    r.append(float(np.dot(x[:-k], x[k:]) / np.dot(x, x)))
        out[f"lag{k}"] = {"median": float(np.median(r)), "max": float(np.max(r)), "n": len(r)}
    return out


def thinned(pairs, k):
    """thin every series further by the factor k (time order kept)"""
    return [(nm, wf[::k], wr[::k], gf * k, gr * k) for nm, wf, wr, gf, gr in pairs]


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name.startswith("thin:"):          # check of residual correlation, e.g. thin:tyk2:2
            _, nm, k = name.split(":")
            t1 = time.time()
            pairs = thinned(load(nm), int(k))
            res = {"data": nm, "extra_thinning": int(k), "n_per_direction": sorted({len(p[1]) for p in pairs}),
                   "autocorr": autocorr(pairs), "disp": dispersion(pairs)}
            print(json.dumps(res["autocorr"]), flush=True)
            if nm != "benzene":
                res["C"] = ev.part_c(pairs)
            res["sec"] = round(time.time() - t1, 1)
            with open(os.path.join(ev.RES, f"d106q_{nm}_thin{k}.json"), "w") as fp:
                json.dump(res, fp, indent=1)
            print("done", name, res["sec"], flush=True)
            continue
        if name.startswith("disp:"):          # only the dispersion check, e.g. disp:tyk2 disp:benzene
            nm = name[5:]
            with open(os.path.join(ev.RES, f"d106q_{nm}_disp.json"), "w") as fp:
                json.dump({"data": nm, "results": dispersion(load(nm))}, fp, indent=1)
            continue
        t0 = time.time()
        pairs = load(name)
        info = [{"pair": p[0], "n_F": len(p[1]), "n_R": len(p[2]), "g_F": p[3], "g_R": p[4],
                 "sd_WF": float(np.std(p[1])), "diss": float(p[1].mean() + p[2].mean())} for p in pairs]
        print(json.dumps(info), flush=True)
        with open(os.path.join(ev.RES, f"d106q_{name}_pairs.json"), "w") as fp:
            json.dump(info, fp, indent=1)
        for part, fn in (("C", ev.part_c), ("D", ev.part_d)):
            t1 = time.time()
            res = fn(pairs)
            with open(os.path.join(ev.RES, f"d106q_{name}_{part}.json"), "w") as fp:
                json.dump({"data": name, "part": part, "sec": round(time.time() - t1, 1), "results": res}, fp, indent=1)
            print("done", name, part, round(time.time() - t1, 1), flush=True)
        print("total", name, round(time.time() - t0, 1), flush=True)

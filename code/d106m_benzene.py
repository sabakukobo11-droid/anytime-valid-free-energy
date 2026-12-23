"""D106m: 分子系の公開データ（ベンゼン溶媒和, GROMACS, alchemtest）での閾値判断の試験（2026-12-23）

データ: alchemtest.gmx.load_benzene（Coulomb 5 窓・VDW 16 窓, 各窓 40 ns, 4001 フレーム）
仕事: 隣り合う窓 (a, b) について
  W_F = u_b - u_a（窓 a の標本）, W_R = u_a - u_b（窓 b の標本）  [kT]
  瞬時切り替えなので Crooks (A3) は厳密に成り立つ。
相関: pymbar の統計的非効率 g で間引く（ceil(g) ごと）。時間順は保つ。
試行: 間引いた系列を時間順に長さ L の連続ブロックに切り、1 ブロック = 1 試行（ブロックは重ならない）。
真値の代わり: そのブロックを除いた残り全部の BAR 推定値（試行と独立な参照値）。
判断の規則: d106j と同じ（20 組ごとに見て、区間が θ を外れたら止める。上限 L 組）。
  θ = 参照値: どちらの判断も誤り → 誤判断率
  θ = 参照値 ± δ: δ = その窓の組の固定 N=L の BAR 95% 区間の半幅（全ブロックの中央値）
比べる区間: AV-BAR / BAR（漸近 95%）/ Bonferroni（α/K, K = L/20 回の検査）
事前の予測: θ = 参照値で BAR の誤判断率は 0.05 を大きく超え、AV-BAR は 0.05 以下。
"""
import json
import sys
import time

import numpy as np
from scipy.stats import norm

import d106h_stopping_v2 as h

LOOK = h.LOOK


def load_pairs(T=300.0):
    import warnings
    warnings.filterwarnings("ignore")
    from alchemtest.gmx import load_benzene
    from alchemlyb.parsing.gmx import extract_u_nk
    from pymbar import timeseries
    pairs = []
    for leg, files in load_benzene().data.items():
        U = [extract_u_nk(f, T=T) for f in files]
        bystate = {}
        for df in U:
            key = df.index[0][1:]
            bystate[key[0] if len(key) == 1 else key] = df
        cols = list(U[0].columns)
        for i in range(len(cols) - 1):
            a, b = cols[i], cols[i + 1]
            wf = (bystate[a][b] - bystate[a][a]).to_numpy()
            wr = (bystate[b][a] - bystate[b][b]).to_numpy()
            gf = int(np.ceil(timeseries.statistical_inefficiency(wf)))
            gr = int(np.ceil(timeseries.statistical_inefficiency(wr)))
            pairs.append((f"{leg}{i}", wf[::gf], wr[::gr], gf, gr))
    return pairs


def bar_point(wf, wr):
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (h.fermi(wf - mid) - h.fermi(wr + mid)).sum() > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def decide(lo, hi, theta):
    R, K = lo.shape
    below = np.nan_to_num(hi, nan=np.inf) < theta[:, None]
    above = np.nan_to_num(lo, nan=-np.inf) > theta[:, None]
    hit = below | above
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), K - 1)
    dec = np.where(hit.any(axis=1), np.where(below[np.arange(R), first], -1, 1), 0)
    return dec, (first + 1) * LOOK


def run(L):
    h.NMAX = L
    K = L // LOOK
    zb = norm.ppf(1 - 0.025 / K)
    reps = []  # (pair, ref, av_lo, av_hi, est, se)
    for name, wf, wr, gf, gr in PAIRS:
        n = min(len(wf), len(wr))
        nb = n // L
        for j in range(nb):
            s = slice(j * L, (j + 1) * L)
            keep = np.r_[0:j * L, (j + 1) * L:n]
            ref = bar_point(wf[keep], wr[keep])
            p = h.av_bar_path(wf[s], wr[s], h.make_grid(ref))
            est, se = h.bar_path(wf[s], wr[s])
            reps.append((name, ref, p[:, 0], p[:, 1], est, se))
    names = np.array([r[0] for r in reps])
    ref = np.array([r[1] for r in reps])
    av_lo = np.array([r[2] for r in reps]); av_hi = np.array([r[3] for r in reps])
    est = np.array([r[4] for r in reps]); se = np.array([r[5] for r in reps])
    R = len(reps)
    meth = {"AV-BAR": (av_lo, av_hi),
            "BAR": (est - h.Z95 * se, est + h.Z95 * se),
            "Bonferroni": (est - zb * se, est + zb * se)}
    # δ: 窓の組ごとの固定 N=L BAR 半幅の中央値
    delta = np.empty(R)
    for nm in set(names):
        m = names == nm
        delta[m] = np.median(h.Z95 * se[m, -1])
    out = {"L": L, "K": K, "R": R, "n_pairs_windows": len(set(names)),
           "width_ratio_fixedN_median": float(np.median((av_hi[:, -1] - av_lo[:, -1]) / (2 * h.Z95 * se[:, -1]))),
           "width_ratio_fixedN_range_by_window": None,
           "coverage_fixedN": {m: float(((lo[:, -1] <= ref) & (ref <= hi[:, -1])).mean()) for m, (lo, hi) in meth.items()},
           "rows": []}
    rat = [(np.median(((av_hi[:, -1] - av_lo[:, -1]) / (2 * h.Z95 * se[:, -1]))[names == nm])) for nm in sorted(set(names))]
    out["width_ratio_fixedN_range_by_window"] = [float(min(rat)), float(max(rat))]
    sd = {p[0]: float(np.std(p[1])) for p in PAIRS}
    out["by_window"] = [{"pair": nm, "sd_WF": sd[nm], "blocks": int((names == nm).sum()),
                         "av_width_median": float(np.median((av_hi[:, -1] - av_lo[:, -1])[names == nm])),
                         "bar_width_median": float(np.median((2 * h.Z95 * se[:, -1])[names == nm])),
                         "ratio_median": float(r)}
                        for nm, r in zip(sorted(set(names)), rat)]
    for mult in (0.0, -1.0, 1.0, -2.0, 2.0):
        theta = ref + mult * delta
        for m, (lo, hi) in meth.items():
            dec, nn = decide(lo, hi, theta)
            if mult == 0:
                wrong = dec != 0; correct = np.zeros(R, bool)
            else:
                truth = 1 if mult < 0 else -1
                wrong = dec == -truth; correct = dec == truth
            pw = wrong.mean()
            row = {"offset_delta": mult, "method": m, "p_wrong": float(pw),
                   "p_wrong_se": float(np.sqrt(pw * (1 - pw) / R)),
                   "p_correct": float(correct.mean()), "p_none": float((dec == 0).mean()),
                   "n_mean_all": float(nn.mean())}
            out["rows"].append(row)
            print(json.dumps({"L": L, **row}), flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    PAIRS = load_pairs()
    info = [{"pair": p[0], "n_F": len(p[1]), "n_R": len(p[2]), "g_F": p[3], "g_R": p[4],
             "diss": float(p[1].mean() + p[2].mean())} for p in PAIRS]
    print(json.dumps(info), flush=True)
    res = {"pairs": info, "runs": [run(L) for L in (200, 400)]}
    res["sec"] = round(time.time() - t0, 1)
    with open(sys.argv[1] if len(sys.argv) > 1 else "../results/d106m_benzene.json", "w") as fp:
        json.dump(res, fp, indent=1)
    print("done", res["sec"])

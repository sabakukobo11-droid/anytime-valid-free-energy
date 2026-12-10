"""D106k: 群逐次法（Pocock / O'Brien–Fleming 型の境界）との比較（2026-12-09・第三者監査の指摘2への対応）

境界（漸近正規近似・等間隔の K 回の観察・両側 α=0.05）:
  Pocock : 各回 |Z_k| >= c_P で棄却（Z_k = 第 k 回の標準化統計量）。c_P は P(max_k |Z_k| >= c_P) = α
  OBF    : 各回 |Z_k| >= c_O * sqrt(K/k)。c_O は P(max_k |Z_k| sqrt(k/K) >= c_O) = α
  定数は独立な標準正規の増分の部分和で Monte Carlo 計算する（K=10 と K=100）
区間: BAR の推定値 ± (境界) × サンドイッチ標準誤差。第 k 回の観察 = 20k 組
データ: d106h（幅で止める・乱数の種 1068）と d106j（しきい値判断・種 1070）と同じ乱数の列を作り直す
  （両スクリプトとも各試行で順・逆の仕事を NMAX 個ずつ引くだけで、他に乱数を使わない）
注意: 群逐次の境界は観察回数 K と時点を前もって決める必要があり、正規近似に基づく
"""
import numpy as np
import json
import sys
import d106h_stopping_v2 as h
import d106j_decision as j

NMAX = h.NMAX
LOOK = h.LOOK
L = NMAX // LOOK
ALPHA = 0.05


def gs_constants(K, sims=400000, seed=7):
    rng = np.random.default_rng(seed)
    out = {}
    S = np.zeros(sims)
    mx_p = np.zeros(sims)
    mx_o = np.zeros(sims)
    for k in range(1, K + 1):
        S += rng.normal(size=sims)
        mx_p = np.maximum(mx_p, np.abs(S) / np.sqrt(k))
        mx_o = np.maximum(mx_o, np.abs(S) / np.sqrt(K))
    out["pocock"] = float(np.quantile(mx_p, 1 - ALPHA))
    out["obf"] = float(np.quantile(mx_o, 1 - ALPHA))
    return out


def z_path(kind, c, K):
    """各観察時点 (1..K) の z 値"""
    k = np.arange(1, K + 1)
    return np.full(K, c) if kind == "pocock" else c * np.sqrt(K / k)


def bar_paths(name, gen_f, gen_r, seed, R):
    h.rng = np.random.default_rng([seed, sum(map(ord, name))])
    est = np.empty((R, L)); se = np.empty((R, L))
    for r in range(R):
        wf = gen_f(NMAX); wr = gen_r(NMAX)
        est[r], se[r] = h.bar_path(wf, wr)
    return est, se


def main(outp, R):
    c10 = gs_constants(10)
    c100 = gs_constants(100)
    res = {"constants": {"K10": c10, "K100": c100,
                         "bonf10": 2.807034, "bonf100": h.ZBONF, "z95": h.Z95},
           "width_ratio_at_N200_K10": {
               "bonf": 2.807034 / h.Z95, "pocock": c10["pocock"] / h.Z95,
               "obf_final": c10["obf"] / h.Z95},
           "stop": {}, "decision": {}}
    print(json.dumps(res["constants"]), json.dumps(res["width_ratio_at_N200_K10"]), flush=True)
    ns = np.arange(LOOK, NMAX + 1, LOOK)
    for (name, gf, gr, df, w) in j.conditions():
        target = w  # d106h の目標幅は d106j の w と同じ値
        # 幅で止める（d106h と同じデータ）
        est, se = bar_paths(name, gf, gr, 1068, R)
        row = {}
        # 照合用: 普通の BAR の幅で止めた被覆（d106h の bar_stop_cov と一致すれば同じデータ）
        wd = 2 * h.Z95 * se
        kk = np.array([h.first_hit(wd[r], target) for r in range(R)])
        row["bar_check_stop_cov"] = float((np.abs(est - df) <= h.Z95 * se)[np.arange(R), kk].mean())
        for kind in ("pocock", "obf"):
            z = z_path(kind, c100[kind], L)[None, :]
            lo, hi = est - z * se, est + z * se
            wd = hi - lo
            cov = (lo <= df) & (df <= hi)
            k = np.array([h.first_hit(wd[r], target) for r in range(R)])
            c = cov[np.arange(R), k]
            row[kind] = {"stop_cov": float(c.mean()), "stop_n_median": float(np.median(ns[k])),
                         "stop_n_mean": float(np.mean(ns[k])), "cov_all_t": float(np.all(cov, axis=1).mean())}
        res["stop"][name] = row
        print(json.dumps({"stop": name, **row}), flush=True)
        # しきい値判断（d106j と同じデータ）
        est, se = bar_paths(name, gf, gr, 1070, R)
        dec0, _ = j.decide(est - h.Z95 * se, est + h.Z95 * se, df)
        rows = [{"method": "bar_check", "offset": 0.0, "p_wrong": float((dec0 != 0).mean())}]  # d106j と一致するか
        for kind in ("pocock", "obf"):
            z = z_path(kind, c100[kind], L)[None, :]
            lo, hi = est - z * se, est + z * se
            for off in (0.0, -w, -w / 2, w / 2, w):
                dec, n = j.decide(lo, hi, df + off)
                if off == 0:
                    correct = np.zeros(R, bool); wrong = dec != 0
                else:
                    truth = 1 if off < 0 else -1
                    correct = dec == truth; wrong = dec == -truth
                r_ = {"method": kind, "offset": off, "p_correct": float(correct.mean()),
                      "p_wrong": float(wrong.mean()), "p_none": float((dec == 0).mean()),
                      "n_median_decided": float(np.median(n[dec != 0])) if (dec != 0).any() else None,
                      "n_mean_all": float(np.mean(n))}
                rows.append(r_)
                print(json.dumps({"decision": name, **r_}), flush=True)
        res["decision"][name] = rows
    with open(outp, "w") as fp:
        json.dump(res, fp, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "d106k_results.json",
         int(sys.argv[2]) if len(sys.argv) > 2 else 500)

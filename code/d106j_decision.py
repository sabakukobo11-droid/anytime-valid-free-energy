"""D106j: しきい値判断の実験（2026-12-09・動機の書き直しに対応する実験）

判断の規則（区間を20組ごとに見る。上限 NMAX 組）:
  区間の上端 < θ になった時点で「ΔF < θ」と判断して止める
  区間の下端 > θ になった時点で「ΔF > θ」と判断して止める
  NMAX まで判断できなければ「判断なし」
真の値は ΔF（drag は 0）のまま、しきい値 θ を動かす:
  θ = ΔF        : どちらの判断も誤り（帰無仮説の境界）。誤判断率を測る
  θ = ΔF ± δ    : 正しい判断の割合・逆向きの判断の割合・判断までの本数を測る
  δ は各条件の目標幅 w（d106g/h と同じ）の 1/2 と 1 倍
比べる区間: AV-BAR / BAR（漸近分散の95%区間）/ BAR+Bonferroni（α/100）
事前の予測:
  θ = ΔF で BAR の誤判断率は 0.05 を大きく超え（d106h の「毎回覗く」被覆 0.56〜0.60 から 0.40〜0.44 程度）、
  AV-BAR と Bonferroni は 0.05 以下。θ = ΔF ± δ では、AV-BAR は BAR より多くの本数を要し、Bonferroni より少ない。
"""
import numpy as np
import json
import sys
import time
import d106h_stopping_v2 as h

NMAX = h.NMAX
LOOK = h.LOOK


def decide(lo, hi, theta):
    """各試行の (判断, 判断した本数)。判断: -1 = ΔF<θ, +1 = ΔF>θ, 0 = 判断なし"""
    R, L = lo.shape
    below = np.nan_to_num(hi, nan=np.inf) < theta
    above = np.nan_to_num(lo, nan=-np.inf) > theta
    hit = below | above
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), L - 1)
    dec = np.where(hit.any(axis=1),
                   np.where(below[np.arange(R), first], -1, 1), 0)
    n = (first + 1) * LOOK
    return dec, n


def run(name, gen_f, gen_r, df, w, R):
    h.rng = np.random.default_rng([1070, sum(map(ord, name))])
    t0 = time.time()
    grid = np.arange(df - 4.0, df + 4.0, 0.01)
    L = NMAX // LOOK
    av_lo = np.empty((R, L)); av_hi = np.empty((R, L))
    est = np.empty((R, L)); se = np.empty((R, L))
    for r in range(R):
        wf = gen_f(NMAX); wr = gen_r(NMAX)
        p = h.av_bar_path(wf, wr, grid)
        av_lo[r], av_hi[r] = p[:, 0], p[:, 1]
        est[r], se[r] = h.bar_path(wf, wr)
    meth = {
        "av": (av_lo, av_hi),
        "bar": (est - h.Z95 * se, est + h.Z95 * se),
        "bonf": (est - h.ZBONF * se, est + h.ZBONF * se),
    }
    res = {"cond": name, "dF": float(df), "w": w, "R": R, "rows": []}
    for off in (0.0, -w, -w / 2, w / 2, w):
        theta = df + off
        for m, (lo, hi) in meth.items():
            dec, n = decide(lo, hi, theta)
            if off == 0:
                correct = np.zeros(R, bool)
                wrong = dec != 0
            else:
                truth = 1 if off < 0 else -1  # θ が真値より下なら正解は「ΔF > θ」
                correct = dec == truth
                wrong = dec == -truth
            row = {"offset": off, "method": m,
                   "p_correct": float(correct.mean()),
                   "p_wrong": float(wrong.mean()),
                   "p_wrong_se": float(np.sqrt(wrong.mean() * (1 - wrong.mean()) / R)),
                   "p_none": float((dec == 0).mean()),
                   "n_median_decided": float(np.median(n[dec != 0])) if (dec != 0).any() else None,
                   "n_mean_all": float(np.mean(n))}
            res["rows"].append(row)
            print(json.dumps({"cond": name, **row}), flush=True)
    res["sec"] = round(time.time() - t0, 1)
    return res


def conditions():
    out = []
    for diss, w in ((1.0, 0.25), (3.0, 0.5), (6.0, 1.0)):
        out.append((f"drag_diss{diss:g}",
                    lambda n, d=diss: h.work_drag(d, n), lambda n, d=diss: h.work_drag(d, n),
                    0.0, w))
    out.append(("stiff_k100_tau0.1",
                lambda n: h.work_stiff(1.0, 100.0, 0.1, n), lambda n: h.work_stiff(100.0, 1.0, 0.1, n),
                0.5 * np.log(100.0), 0.4))
    return out


if __name__ == "__main__":
    outp = sys.argv[1] if len(sys.argv) > 1 else "d106j_results.json"
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    results = {}
    for c in conditions():
        if only and c[0] not in only:
            continue
        results[c[0]] = run(*c, R)
    with open(outp, "w") as fp:
        json.dump(results, fp, indent=1)

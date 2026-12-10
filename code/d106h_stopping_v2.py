"""D106h: 幅で止める実験のやり直し（2026-12-09・監査の指摘1への対応）

d106g との違い:
  - BAR の区間をブートストラップ（100回で被覆が1〜2点低く出ていた）から漸近（サンドイッチ）分散の区間に替える。
    監査（R=300）でサンドイッチ区間はブートストラップ1000回とほぼ同じ被覆・幅だった
  - 各試行で NMAX 組まで全部の時点（20組ごと）の区間を記録する。そこから
      (a) 幅が目標を下回ったら止めた場合の被覆
      (b) 本数を固定した対照（BAR が止まった本数の中央値で固定）の被覆
      (c) 時点ごとの幅の中央値（本数と幅の図）
    を同じデータで出す
  - Bonferroni（100回覗く前提で α/100）を付けた BAR も同じ止め方で比べる
事前の予測:
  止めたことが原因なら (a) の BAR の被覆は (b) より明確に低い。差がなければ d106g の低下は再標本数の不足だった
"""
import numpy as np
import json
import sys
import time

ALPHA = 0.05
NMAX = 2000
LOOK = 20
LEVEL = np.log(2 / ALPHA)
C_GRID = np.linspace(0.02, 0.98, 25)
Z95 = 1.959964
ZBONF = 3.480756  # 両側 α/100
rng = np.random.default_rng(1068)


def work_drag(diss, n):
    s2 = 2.0 * diss
    return rng.normal(s2 / 2, np.sqrt(s2), n)


def work_stiff(k_from, k_to, tau, n):
    steps = max(200, int(tau / 0.002))
    ks = np.linspace(k_from, k_to, steps + 1)
    dt = tau / steps
    x = rng.normal(0, 1 / np.sqrt(k_from), n)
    w = np.zeros(n)
    for j in range(steps):
        w += 0.5 * (ks[j + 1] - ks[j]) * x * x
        k = ks[j + 1]
        a = np.exp(-k * dt)
        x = x * a + np.sqrt((1 - a * a) / k) * rng.normal(size=n)
    return w


def fermi(z):
    return 0.5 * (1.0 - np.tanh(z / 2.0))


def av_bar_path(wf, wr, grid):
    """AV-BAR を1組ずつ更新し、20組ごとの区間 (lo, hi) を返す"""
    cum = np.zeros((2, len(grid), len(C_GRID)))
    rejected = np.zeros(len(grid), bool)
    out = []
    for n0 in range(0, NMAX, LOOK):
        d = fermi(wf[None, n0:n0 + LOOK] - grid[:, None]) - fermi(wr[None, n0:n0 + LOOK] + grid[:, None])
        for side, s in enumerate((+1.0, -1.0)):
            terms = np.log1p(s * C_GRID[None, :, None] * d[:, None, :])
            c = cum[side][:, :, None] + np.cumsum(terms, axis=2)
            top = c.max(axis=1, keepdims=True)
            mix = (top + np.log(np.mean(np.exp(c - top), axis=1, keepdims=True)))[:, 0, :]
            rejected |= (mix >= LEVEL).any(axis=1)
            cum[side] = c[:, :, -1]
        ok = ~rejected
        out.append((grid[ok].min(), grid[ok].max()) if ok.any() else (np.nan, np.nan))
    return np.array(out)


def bar_path(wf, wr):
    """20組ごとの BAR 推定値と標準誤差（サンドイッチ）"""
    ns = np.arange(LOOK, NMAX + 1, LOOK)
    lo = np.full(len(ns), -30.0)
    hi = np.full(len(ns), 30.0)
    mask = np.arange(NMAX)[None, :] < ns[:, None]
    for _ in range(50):
        mid = (lo + hi) / 2
        gap = ((fermi(wf[None, :] - mid[:, None]) - fermi(wr[None, :] + mid[:, None])) * mask).sum(axis=1)
        up = gap > 0
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    est = (lo + hi) / 2
    se = np.empty(len(ns))
    for k, n in enumerate(ns):
        a = fermi(wf[:n] - est[k])
        b = fermi(wr[:n] + est[k])
        deriv = np.mean(a * (1 - a)) + np.mean(b * (1 - b))
        se[k] = np.sqrt((a.var() + b.var()) / n) / deriv
    return est, se


def make_grid(df):
    """候補 ΔF0 の格子。ΔF±4 は 0.01 刻み、その外側 ΔF±15 までは 0.1 刻み
    （2026-12-09 第三者監査: ±4 だけでは本数が少ないとき区間の端が格子の端で切れていた）"""
    return np.concatenate([np.arange(df - 15.0, df - 4.0, 0.1),
                           np.arange(df - 4.0, df + 4.0, 0.01),
                           np.arange(df + 4.0, df + 15.0 + 1e-9, 0.1)])


def first_hit(width, target):
    idx = np.where(width < target)[0]
    return idx[0] if len(idx) else len(width) - 1


def run(name, gen_f, gen_r, df, target, R):
    global rng
    rng = np.random.default_rng([1068, sum(map(ord, name))])  # 条件ごとに別の乱数列（並列実行しても重ならない）
    t0 = time.time()
    # 保存済みの結果（results/d106h_part*.json）はこの ±4 の格子で計算した。
    # 表 IV の値は広げた格子 make_grid でも同じ（2026-12-09 に2条件で完全一致を確認）。
    # 本数が少ないときの幅（図1の t≤400）は d106h_smallt.py が make_grid で計算し直している。
    grid = np.arange(df - 4.0, df + 4.0, 0.01)
    L = NMAX // LOOK
    av_lo = np.empty((R, L)); av_hi = np.empty((R, L))
    est = np.empty((R, L)); se = np.empty((R, L))
    for r in range(R):
        wf = gen_f(NMAX); wr = gen_r(NMAX)
        p = av_bar_path(wf, wr, grid)
        av_lo[r], av_hi[r] = p[:, 0], p[:, 1]
        est[r], se[r] = bar_path(wf, wr)
    ns = np.arange(LOOK, NMAX + 1, LOOK)
    res = {"cond": name, "dF": float(df), "target": target, "R": R}
    meth = {
        "av": (av_lo, av_hi),
        "bar": (est - Z95 * se, est + Z95 * se),
        "bonf": (est - ZBONF * se, est + ZBONF * se),
    }
    stop_idx = {}
    for m, (lo, hi) in meth.items():
        w = hi - lo
        cov = (lo <= df) & (df <= hi)
        k = np.array([first_hit(np.nan_to_num(w[r], nan=np.inf), target) for r in range(R)])
        stop_idx[m] = k
        c = cov[np.arange(R), k]
        res[f"{m}_stop_cov"] = float(c.mean())
        res[f"{m}_stop_cov_se"] = float(np.sqrt(c.mean() * (1 - c.mean()) / R))
        res[f"{m}_stop_n_median"] = float(np.median(ns[k]))
        res[f"{m}_stop_n_mean"] = float(np.mean(ns[k]))
        res[f"{m}_hit"] = float(np.mean(w[np.arange(R), k] < target))
        res[f"{m}_cov_all_t"] = float(np.all(cov, axis=1).mean())  # 毎回覗いて一度も外さない割合
        res[f"{m}_width_median_by_n"] = [float(np.nanmedian(w[:, j])) for j in range(L)]
        res[f"{m}_cov_by_n"] = [float(cov[:, j].mean()) for j in range(L)]
    # 固定 N の対照: BAR が止まった本数の中央値に固定
    j0 = int(np.median(stop_idx["bar"]))
    res["fixed_n"] = int(ns[j0])
    for m, (lo, hi) in meth.items():
        cov = (lo[:, j0] <= df) & (df <= hi[:, j0])
        res[f"{m}_fixed_cov"] = float(cov.mean())
        res[f"{m}_fixed_width_median"] = float(np.nanmedian(hi[:, j0] - lo[:, j0]))
    res["sec"] = round(time.time() - t0, 1)
    short = {k: v for k, v in res.items() if not isinstance(v, list)}
    print(json.dumps(short, ensure_ascii=False), flush=True)
    return res


def conditions():
    out = []
    for diss, target in ((1.0, 0.25), (3.0, 0.5), (6.0, 1.0)):
        out.append((f"drag_diss{diss:g}",
                    lambda n, d=diss: work_drag(d, n), lambda n, d=diss: work_drag(d, n),
                    0.0, target))
    df = 0.5 * np.log(100.0)
    out.append(("stiff_k100_tau0.1",
                lambda n: work_stiff(1.0, 100.0, 0.1, n), lambda n: work_stiff(100.0, 1.0, 0.1, n),
                df, 0.4))
    return out


if __name__ == "__main__":
    outp = sys.argv[1] if len(sys.argv) > 1 else "d106h_results.json"
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    results = {}
    for c in conditions():
        if only and c[0] not in only:
            continue
        results[c[0]] = run(*c, R)
    with open(outp, "w") as fp:
        json.dump({"NMAX": NMAX, "LOOK": LOOK, "results": results}, fp, indent=1)

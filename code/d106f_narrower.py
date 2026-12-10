"""D106f: e過程の区間幅を縮める試み（2026-12-05）

比較する方法（いずれも各側 alpha/2、非負の検定(超)マルチンゲール → Ville の不等式で全時点一様に有効）
  M0: 旧版。係数 c を 25 点の固定格子で混合（d106c と同じ）
  P1: 係数 c_t を過去のデータだけから決める（逐次の推定値で決める plug-in 係数）
  P2: 指数 theta を {1/8, 1/4, 1/2, 1} で混合し、各 theta で P1 の係数
      Y_theta = exp(-theta (W - dF0)) は theta<=1 なら Jensen により帰無仮説の下で平均 <= 1
系: 引きずるトラップ（散逸 1, 3, 6）と、ばね定数を上げる系（k 1->10 tau=1, k 1->100 tau=0.1）
"""
import numpy as np
import json
import sys
import time

rng = np.random.default_rng(1066)
ALPHA = 0.05
N, R = 200, 200
LEVEL = np.log(2 / ALPHA)
C_GRID = np.linspace(0.02, 0.98, 25)
THETAS = (0.125, 0.25, 0.5, 1.0)
C_MAX = 0.9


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


def log_ratio(w, grid, sign):
    """log Y の行列 (候補数 G, 本数 n)。順(sign=+1): -(W - dF0)、逆(sign=-1): -(W + dF0)"""
    return np.clip(-(w[None, :] - sign * grid[:, None]), -700, 700)


def crossed_fixed(logy):
    """M0: 固定格子の係数で混合した過程が一度でも LEVEL を超えたか（候補ごと）"""
    y = np.exp(logy)
    terms = np.log1p(C_GRID[None, :, None] * (y[:, None, :] - 1))
    cum = np.cumsum(terms, axis=2)
    top = cum.max(axis=1, keepdims=True)
    mix = (top + np.log(np.mean(np.exp(cum - top), axis=1, keepdims=True)))[:, 0, :]
    return (mix >= LEVEL).any(axis=1)


def path_plugin(logy):
    """P1 の対数過程 (G, n)。係数 c_t は t-1 本目までの推定値だけで決める（予測可能）"""
    g, n = logy.shape
    y = np.exp(logy)
    x = y - 1.0
    x_est = np.minimum(y, 1e6) - 1.0          # 推定用だけ上限を付ける（妥当性には影響しない）
    s1 = np.zeros(g)                          # 過去の和
    s2 = np.zeros(g)                          # 過去の二乗和
    total = np.zeros(g)
    out = np.empty((g, n))
    for t in range(n):
        m = s1 / (t + 1)                      # 事前値 0 を1本ぶん含めた平均
        v = (1.0 + s2) / (t + 1) - m * m      # 事前分散 1 を含めた分散
        c = np.clip(m / (np.maximum(v, 1e-12) + m * m), 0.0, C_MAX)
        total = total + np.log1p(c * x[:, t])
        out[:, t] = total
        s1 += x_est[:, t]
        s2 += x_est[:, t] ** 2
    return out


def crossed_plugin(logy):
    """P1: theta=1 の plug-in 係数の過程が一度でも LEVEL を超えたか"""
    return (path_plugin(logy) >= LEVEL).any(axis=1)


def fermi(z):
    """1 / (1 + e^z) を桁あふれなしで"""
    return 0.5 * (1.0 - np.tanh(z / 2.0))


def crossed_bar(wf, wr, grid):
    """B1: 有界な差 D = fermi(Wf - dF0) - fermi(Wr + dF0)（-1〜1）。
    Crooks の恒等式から dF0 が真値なら E[D] = 0（BAR の推定式と同じ前提、順・逆を同数で対にする）。
    dF0 が真値より大きいと E[D] > 0、小さいと E[D] < 0。
    上側: prod(1 + c D)、下側: prod(1 - c D)、c は固定格子で混合。各側 LEVEL = log(2/alpha)。
    戻り値: (上側で棄却, 下側で棄却) の候補ごとの真偽"""
    d = fermi(wf[None, :] - grid[:, None]) - fermi(wr[None, :] + grid[:, None])
    out = []
    for s in (+1.0, -1.0):
        terms = np.log1p(s * C_GRID[None, :, None] * d[:, None, :])
        cum = np.cumsum(terms, axis=2)
        top = cum.max(axis=1, keepdims=True)
        mix = (top + np.log(np.mean(np.exp(cum - top), axis=1, keepdims=True)))[:, 0, :]
        out.append((mix >= LEVEL).any(axis=1))
    return out[0], out[1]


def crossed_theta_mix(logy):
    """P2: theta ごとの P1 過程を等重みで平均した過程が一度でも LEVEL を超えたか"""
    paths = np.stack([path_plugin(th * logy) for th in THETAS])
    top = paths.max(axis=0)
    mix = top + np.log(np.mean(np.exp(paths - top), axis=0))
    return (mix >= LEVEL).any(axis=1)


# ---------------- 比較対象: BAR のブートストラップ 95% CI（固定 N の幅だけ） ----------------
def bar_solve(wf, wr):
    """各行で BAR の推定式を二分法で解く（順・逆同数）"""
    lo = np.full(wf.shape[0], -30.0)
    hi = np.full(wf.shape[0], 30.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        gap = fermi(wf - mid[:, None]).sum(axis=1) - fermi(wr + mid[:, None]).sum(axis=1)
        up = gap > 0
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    return (lo + hi) / 2


def bar_boot(wf, wr, reps=200):
    n = len(wf)
    i = rng.integers(0, n, (reps, n))
    j = rng.integers(0, n, (reps, n))
    est = bar_solve(wf[i], wr[j])
    return np.percentile(est, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])


def interval_from(rej_up, rej_lo, grid):
    ok = ~(rej_up | rej_lo)
    if not ok.any():
        return np.nan, np.nan
    return grid[ok].min(), grid[ok].max()


def run(name, gen_f, gen_r, df, grid):
    t0 = time.time()
    st = {k: [] for k in ("m0_cov", "m0_w", "b1_cov", "b1_w", "bar_cov", "bar_w")}
    for rep in range(R):
        wf = gen_f(N)
        wr = gen_r(N)
        lo, hi = interval_from(crossed_fixed(log_ratio(wf, grid, +1)),
                               crossed_fixed(log_ratio(wr, grid, -1)), grid)
        st["m0_cov"].append(lo <= df <= hi)
        st["m0_w"].append(hi - lo)
        lo, hi = interval_from(*crossed_bar(wf, wr, grid), grid)
        st["b1_cov"].append(lo <= df <= hi)
        st["b1_w"].append(hi - lo)
        lo, hi = bar_boot(wf, wr)
        st["bar_cov"].append(lo <= df <= hi)
        st["bar_w"].append(hi - lo)
    res = {"cond": name, "dF": float(df)}
    for k, v in st.items():
        v = np.array(v, float)
        res[k] = float(np.nanmedian(v)) if k.endswith("_w") else float(np.mean(v))
    res["b1_over_bar"] = res["b1_w"] / res["bar_w"]
    res["m0_over_bar"] = res["m0_w"] / res["bar_w"]
    res["sec"] = round(time.time() - t0, 1)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


if __name__ == "__main__":
    conds = []
    for diss in (1.0, 3.0, 6.0):
        conds.append((f"drag_diss{diss:g}",
                      lambda n, d=diss: work_drag(d, n), lambda n, d=diss: work_drag(d, n),
                      0.0, np.arange(-15, 15, 0.01)))
    for k1, tau in ((10.0, 1.0), (100.0, 0.1)):
        df = 0.5 * np.log(k1)
        conds.append((f"stiff_k{k1:g}_tau{tau:g}",
                      lambda n, k1=k1, tau=tau: work_stiff(1.0, k1, tau, n),
                      lambda n, k1=k1, tau=tau: work_stiff(k1, 1.0, tau, n),
                      df, np.arange(df - 15, df + 15, 0.01)))
    results = {}
    for c in conds:
        results[c[0]] = run(*c)
    with open(sys.argv[1] if len(sys.argv) > 1 else "d106f_results.json", "w") as fp:
        json.dump({"N": N, "R": R, "results": results}, fp, indent=1)

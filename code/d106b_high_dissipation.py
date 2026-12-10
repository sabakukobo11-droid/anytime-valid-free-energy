# D106b: 散逸の大きい領域（事前登録の反証領域）。使い方: python d106b_high_dissipation.py out.json K1 tau1,tau2
"""D106 検証: Jarzynski/Crooks × e過程で自由エネルギー差の随時有効な信頼区間
系: 調和トラップのブラウン粒子（過減衰, beta=1, gamma=1）。ばね定数を k0->k1 に時間 tau で線形に変える。
    緩和ステップは OU 厳密解（平衡を厳密に保つ）→ Jarzynski が離散化誤差なしで成立。
    真値 dF = 0.5*ln(k1/k0)。
比較: (a) e過程（順方向で上限・逆方向で下限、λ混合の検定マルチンゲール、各側 alpha/2）
      (b) 順方向の指数平均のブートストラップ 95% CI
      (c) BAR（順＋逆）のブートストラップ 95% CI
評価: 固定 N での被覆率・幅、および「途中で何度も覗く」ときの被覆率（随時有効性）
事前の予測（CLAUDE.md D106）: 正しければ散逸が大きい引っ張りでも e過程の被覆率は名目どおり（指数平均は偏る）。
  間違っていれば、そこで区間が使えないほど広くなる（BAR の5倍超を「使えない」とする）。
"""
import numpy as np, json, sys, time

rng = np.random.default_rng(106)
K0, K1 = 1.0, float(sys.argv[2])
DF = 0.5 * np.log(K1 / K0)
ALPHA = 0.05
N = 200          # 片方向あたりの軌道数
R = 200          # 繰り返し
B = 200          # ブートストラップ回数
LOOKS = list(range(20, N + 1, 20))
LAMS = np.linspace(0.02, 0.98, 25)
GRID = np.arange(DF - 15, DF + 15, 0.01)


def work(k_from, k_to, tau, n):
    M = max(200, int(tau / 0.002))
    ks = np.linspace(k_from, k_to, M + 1)
    dt = tau / M
    x = rng.normal(0, 1 / np.sqrt(k_from), n)
    W = np.zeros(n)
    for j in range(M):
        W += 0.5 * (ks[j + 1] - ks[j]) * x * x   # 位置を固定してばねを変える＝仕事
        k = ks[j + 1]
        a = np.exp(-k * dt)
        x = x * a + np.sqrt((1 - a * a) / k) * rng.normal(size=n)
    return W


def eprocess_interval(Wf, Wr, upto):
    """GRID 上で upto 本目までに一度も棄却されなかった dF0 の範囲（各側 alpha/2）"""
    thr = np.log(2 / ALPHA)
    out = []
    for W, sgn in ((Wf[:upto], +1), (Wr[:upto], -1)):
        # 順: E = exp(-(W - dF0)) は dF0 > dF で平均>1 → 上側を棄却
        # 逆: E = exp(-(W + dF0)) は dF0 < dF で平均>1 → 下側を棄却
        logE = -(W[None, :] - sgn * GRID[:, None])          # (G, n)
        E = np.exp(np.clip(logE, -700, 700))
        # λ混合: K_n = mean_λ prod_i (1 + λ(E_i - 1))
        logterms = np.log1p(LAMS[None, :, None] * (E[:, None, :] - 1))  # (G, L, n)
        cum = np.cumsum(logterms, axis=2)
        mx = cum.max(axis=1, keepdims=True)
        logK = (mx + np.log(np.mean(np.exp(cum - mx), axis=1, keepdims=True)))[:, 0, :]
        rejected = (logK >= thr).any(axis=1)                 # 一度でも閾値超え
        out.append(rejected)
    ok = ~(out[0] | out[1])
    if not ok.any():
        return np.nan, np.nan
    return GRID[ok].min(), GRID[ok].max()


def exp_avg(W):
    m = W.min()
    return m - np.log(np.mean(np.exp(-(W - m)), axis=-1))


def bar_vec(Wf, Wr):
    """Wf:(B,nf) Wr:(B,nr) の各行で BAR を二分法で解く"""
    nf, nr = Wf.shape[1], Wr.shape[1]
    M = np.log(nf / nr)
    lo = np.full(Wf.shape[0], -20.0); hi = np.full(Wf.shape[0], 20.0)
    def g(d):
        a = np.sum(1 / (1 + np.exp(np.clip(M + Wf - d[:, None], -700, 700))), axis=1)
        b = np.sum(1 / (1 + np.exp(np.clip(-M + Wr + d[:, None], -700, 700))), axis=1)
        return a - b          # d について増加
    for _ in range(60):
        mid = (lo + hi) / 2
        s = g(mid) > 0
        hi = np.where(s, mid, hi); lo = np.where(s, lo, mid)
    return (lo + hi) / 2


def boot_ci(Wf, Wr, upto):
    f, r = Wf[:upto], Wr[:upto]
    i = rng.integers(0, upto, (B, upto)); j = rng.integers(0, upto, (B, upto))
    ea = exp_avg(f[i]); br = bar_vec(f[i], r[j])
    q = [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]
    return np.percentile(ea, q), np.percentile(br, q)


results = {}
for tau in [float(t) for t in sys.argv[3].split(",")]:
    t0 = time.time()
    Wf_all = work(K0, K1, tau, N * R).reshape(R, N)
    Wr_all = work(K1, K0, tau, N * R).reshape(R, N)
    diss = float(np.mean(Wf_all) - DF)
    jar = float(np.mean(np.exp(-(Wf_all - DF))))
    stats = {k: [] for k in ("e_cov", "e_w", "ea_cov", "ea_w", "bar_cov", "bar_w", "ea_bias",
                             "e_any", "bar_any", "ea_any")}
    for rep in range(R):
        Wf, Wr = Wf_all[rep], Wr_all[rep]
        lo, hi = eprocess_interval(Wf, Wr, N)
        stats["e_cov"].append(lo <= DF <= hi); stats["e_w"].append(hi - lo)
        (a1, a2), (b1, b2) = boot_ci(Wf, Wr, N)
        stats["ea_cov"].append(a1 <= DF <= a2); stats["ea_w"].append(a2 - a1)
        stats["bar_cov"].append(b1 <= DF <= b2); stats["bar_w"].append(b2 - b1)
        stats["ea_bias"].append(exp_avg(Wf) - DF)
        # 覗き見: 各 look で区間を見て、どこかで真値を外したら失敗
        if rep < 100:
            miss_bar = miss_ea = False
            for n in LOOKS:
                (a1, a2), (b1, b2) = boot_ci(Wf, Wr, n)
                miss_ea |= not (a1 <= DF <= a2); miss_bar |= not (b1 <= DF <= b2)
            stats["bar_any"].append(not miss_bar); stats["ea_any"].append(not miss_ea)
            stats["e_any"].append(lo <= DF <= hi)   # e過程は構成上「全時点で」の区間
    res = {"tau": tau, "dissipation<W>-dF": diss, "jarzynski_check_mean_e^-(W-dF)": jar,
           "sd_W": float(Wf_all.std())}
    for k, v in stats.items():
        v = np.array(v, float)
        res[k] = float(np.nanmean(v)) if "cov" in k or "any" in k or "bias" in k else float(np.nanmedian(v))
    res["sec"] = round(time.time() - t0, 1)
    results[str(tau)] = res
    print(json.dumps(res, ensure_ascii=False), flush=True)

with open(sys.argv[1] if len(sys.argv) > 1 else "d106_results.json", "w") as fp:
    json.dump({"DF": DF, "N": N, "R": R, "B": B, "results": results}, fp, indent=1)

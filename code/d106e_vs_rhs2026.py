"""D106e: e過程 vs Rajaganapathy-Hua-Salapaka (PRE 113, 034135, 2026) の信頼限界（2026-12-05）
RHS の区間（論文の Theorem 3 をそのまま実装）:
  Lemma 1: 経験的 Bernstein（Maurer-Pontil）を Y=exp(-W) に適用。範囲 R = e^{-Wmin} - e^{-Wmax} が必要
  Lemma 2: DKWM（経験 CDF）。a, b は標本点上で最適化（論文の Remark どおり）
  Theorem 3: 両者を Fréchet で組み合わせ、δ=η=α/2
  順方向の仕事だけを使う。範囲 [Wmin, Wmax] の決め方を2通り試す:
    'data'  : 標本の最小・最大（論文 III D 1 の方法）
    'known' : 既知の範囲。引きずるトラップは平均±8σ（真の σ を使う＝装置の限界の代わり。外れる確率 ~1e-15）
              ばね定数を上げる系は物理的に W>=0 なので Wmin=0, Wmax=∞（e^{-Wmax}=0）
e過程: d106c と同じ（順で上限・逆で下限、λ 25点の混合、各側 α/2）。順・逆 N 本ずつ＝合計 2N 本
公平のため RHS は「順 N 本」と「順 2N 本（同じ総本数）」の両方を出す
覗く: 20本ごとに区間を見て、一度でも真値を外したら失敗（RHS は区間が出ない時点＝全体を覆うとみなす）
"""
import numpy as np, json, sys, time

rng = np.random.default_rng(1065)
ALPHA = 0.05
N, R = 200, 200
LOOKS = list(range(20, N + 1, 20))
LAMS = np.linspace(0.02, 0.98, 25)
THR = np.log(2 / ALPHA)


def work_drag(diss, n):
    s2 = 2.0 * diss
    return rng.normal(s2 / 2, np.sqrt(s2), n)


def work_stiff(k_from, k_to, tau, n):
    M = max(200, int(tau / 0.002))
    ks = np.linspace(k_from, k_to, M + 1); dt = tau / M
    x = rng.normal(0, 1 / np.sqrt(k_from), n); W = np.zeros(n)
    for j in range(M):
        W += 0.5 * (ks[j + 1] - ks[j]) * x * x
        k = ks[j + 1]; a = np.exp(-k * dt)
        x = x * a + np.sqrt((1 - a * a) / k) * rng.normal(size=n)
    return W


# ---------------- e過程（d106c と同じ） ----------------
def e_interval(Wf, Wr, grid):
    out = []
    for W, sgn in ((Wf, +1), (Wr, -1)):
        logE = np.clip(-(W[None, :] - sgn * grid[:, None]), -700, 700)
        E = np.exp(logE)
        lt = np.log1p(LAMS[None, :, None] * (E[:, None, :] - 1))
        cum = np.cumsum(lt, axis=2)
        mx = cum.max(axis=1, keepdims=True)
        logK = (mx + np.log(np.mean(np.exp(cum - mx), axis=1, keepdims=True)))[:, 0, :]
        out.append((logK >= THR).any(axis=1))
    ok = ~(out[0] | out[1])
    if not ok.any():
        return np.nan, np.nan
    return grid[ok].min(), grid[ok].max()


# ---------------- RHS 2026 Theorem 3 ----------------
def rhs_interval(W, wmin, wmax):
    """順方向の仕事 W（範囲 [wmin, wmax]）から (下限, 上限)。区間が出ない側は ∓inf。β=1"""
    n = len(W)
    d = ALPHA / 2; eta = ALPHA / 2
    m = wmin                                   # 数値安定のため e^{m} を掛けて扱う
    em_max = 0.0 if not np.isfinite(wmax) else np.exp(-(wmax - m))
    Y = np.exp(-(W - m))                       # e^{m} * e^{-W}
    Yb = Y.mean(); s = Y.std()                 # 論文の σ_N は 1/N の標本標準偏差
    Rg = 1.0 - em_max                          # e^{m} * R
    psi = s * np.sqrt(2 * np.log(3 / d) / n) + Rg * 3 * np.log(3 / d) / n
    up1 = m - np.log(Yb - psi) if Yb > psi else np.inf
    lo1 = m - np.log(Yb + psi)
    # Lemma 2（F(wmin)=0, F(wmax)=1 とする。論文の Remark の記述どおり）
    xi = np.sqrt(np.log(2 / eta) / (2 * n))
    ws = np.sort(W)
    cand = np.concatenate(([wmin], ws, [wmax] if np.isfinite(wmax) else []))
    F = np.searchsorted(ws, cand, side="right") / n
    ea = np.exp(-(cand - m))
    U = ea * (F - 2 * xi) + em_max * (1 - F - 2 * xi)
    Lb = 1.0 * (F + 2 * xi) + ea * (1 - F + 2 * xi)
    Umax = U.max()
    up2 = m - np.log(Umax) if Umax > 0 else np.inf
    lo2 = m - np.log(Lb.min())
    return max(lo1, lo2), min(up1, up2)


def run(name, gen, df, known, grid):
    t0 = time.time()
    Wf_all = gen(2 * N * R).reshape(R, 2 * N)      # 順は 2N 本（RHS の同総本数版のため）
    Wr_all = gen_rev[name](N * R).reshape(R, N)
    st = {k: [] for k in ("e_cov", "e_w", "e_any",
                          "rd_cov", "rd_w", "rd_any", "rk_cov", "rk_w", "rk_any",
                          "rd2_cov", "rd2_w", "rk2_cov", "rk2_w", "rk_up_exists")}
    for rep in range(R):
        Wf2 = Wf_all[rep]; Wf = Wf2[:N]; Wr = Wr_all[rep]
        lo, hi = e_interval(Wf, Wr, grid)
        st["e_cov"].append(lo <= df <= hi); st["e_w"].append(hi - lo); st["e_any"].append(lo <= df <= hi)
        for tag, rng_fn in (("rd", lambda x: (x.min(), x.max())), ("rk", known)):
            l, u = rhs_interval(Wf, *rng_fn(Wf))
            st[tag + "_cov"].append(l <= df <= u); st[tag + "_w"].append(u - l)
            if tag == "rk":
                st["rk_up_exists"].append(np.isfinite(u))
            l2, u2 = rhs_interval(Wf2, *rng_fn(Wf2))
            st[tag + "2_cov"].append(l2 <= df <= u2); st[tag + "2_w"].append(u2 - l2)
            miss = False
            for k in LOOKS:
                l, u = rhs_interval(Wf[:k], *rng_fn(Wf[:k]))
                miss |= not (l <= df <= u)
            st[tag + "_any"].append(not miss)
    res = {"cond": name, "dF": df, "dissipation": float(Wf_all.mean() - df)}
    for k, v in st.items():
        v = np.array(v, float)
        if k.endswith("_w"):
            res[k] = float(np.nanmedian(v))       # 上限が出ないと inf → 中央値で表示（e過程の空区間は除く）
        else:
            res[k] = float(np.mean(v))
    res["e_empty"] = int(np.isnan(np.array(st["e_w"], float)).sum())
    res["sec"] = round(time.time() - t0, 1)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


gen_rev = {}
conds = []
for diss in (1.0, 3.0, 6.0):
    nm = f"drag_diss{diss:g}"
    s = np.sqrt(2 * diss)
    gen_rev[nm] = (lambda n, d=diss: work_drag(d, n))
    conds.append((nm, (lambda n, d=diss: work_drag(d, n)), 0.0,
                  (lambda x, d=diss, s=s: (d - 8 * s, d + 8 * s)),
                  np.arange(-15, 15, 0.01)))
for (k1, tau) in ((10.0, 1.0), (100.0, 0.1)):
    nm = f"stiff_k{k1:g}_tau{tau:g}"
    df = 0.5 * np.log(k1)
    gen_rev[nm] = (lambda n, k1=k1, tau=tau: work_stiff(k1, 1.0, tau, n))
    conds.append((nm, (lambda n, k1=k1, tau=tau: work_stiff(1.0, k1, tau, n)), df,
                  (lambda x: (0.0, np.inf)),
                  np.arange(df - 15, df + 15, 0.01)))

which = sys.argv[2].split(",") if len(sys.argv) > 2 else None
results = {}
for c in conds:
    if which and c[0] not in which:
        continue
    results[c[0]] = run(*c)
with open(sys.argv[1] if len(sys.argv) > 1 else "d106e_results.json", "w") as fp:
    json.dump({"N": N, "R": R, "results": results}, fp, indent=1)

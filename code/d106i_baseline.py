"""D106i: 固定 N=200 の BAR 比較基準を作り直す（2026-12-09・監査の指摘3・4への対応）

各条件 R 回。N=200 組（順・逆同数）で次を計算する:
  bar_boot : BAR パーセンタイル・ブートストラップ（再標本 BOOT 回、順・逆を独立に再標本）
  bar_asym : BAR 漸近（サンドイッチ）分散の 95% 区間
  bar_bonf : 同じ分散で Bonferroni（100回覗く前提で両側 α/100）
  覗き（t=20,40,...,200 の10回）でも bar_asym / bar_bonf の被覆を数える
被覆率には二項標準誤差を付ける。幅は t=N での中央値。
"""
import numpy as np
import json
import sys
import time

ALPHA = 0.05
N = 200
LOOK = 20
BOOT = 1000
Z95 = 1.959964
ZBONF = 3.480756


def fermi(z):
    return 0.5 * (1.0 - np.tanh(z / 2.0))


def work_drag(rng, diss, n):
    s2 = 2.0 * diss
    return rng.normal(s2 / 2, np.sqrt(s2), n)


def work_stiff(rng, k_from, k_to, tau, n):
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


def bar_solve(wf, wr):
    lo = np.full(wf.shape[0], -30.0)
    hi = np.full(wf.shape[0], 30.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        gap = fermi(wf - mid[:, None]).sum(1) - fermi(wr + mid[:, None]).sum(1)
        up = gap > 0
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    return (lo + hi) / 2


def sandwich(wf, wr, d):
    a = fermi(wf - d)
    b = fermi(wr + d)
    deriv = np.mean(a * (1 - a)) + np.mean(b * (1 - b))
    return np.sqrt((a.var() + b.var()) / len(wf)) / deriv


def run(name, gen_f, gen_r, df, R):
    rng = np.random.default_rng([1069, sum(map(ord, name))])
    t0 = time.time()
    keys = ("bar_boot", "bar_asym", "bar_bonf")
    cov = {k: [] for k in keys}
    wid = {k: [] for k in keys}
    peek = {"bar_asym": [], "bar_bonf": []}
    for _ in range(R):
        wf = gen_f(rng, N)
        wr = gen_r(rng, N)
        ok = {"bar_asym": True, "bar_bonf": True}
        for t in range(LOOK, N + 1, LOOK):
            d = bar_solve(wf[None, :t], wr[None, :t])[0]
            se = sandwich(wf[:t], wr[:t], d)
            ok["bar_asym"] &= abs(d - df) <= Z95 * se
            ok["bar_bonf"] &= abs(d - df) <= ZBONF * se
        # t = N の区間
        cov["bar_asym"].append(abs(d - df) <= Z95 * se); wid["bar_asym"].append(2 * Z95 * se)
        cov["bar_bonf"].append(abs(d - df) <= ZBONF * se); wid["bar_bonf"].append(2 * ZBONF * se)
        for k in peek:
            peek[k].append(ok[k])
        i = rng.integers(0, N, (BOOT, N))
        j = rng.integers(0, N, (BOOT, N))
        est = bar_solve(wf[i], wr[j])
        lo, hi = np.percentile(est, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        cov["bar_boot"].append(lo <= df <= hi); wid["bar_boot"].append(hi - lo)
    res = {"cond": name, "R": R, "N": N, "BOOT": BOOT}
    for k in keys:
        p = float(np.mean(cov[k]))
        res[f"{k}_cov"] = p
        res[f"{k}_cov_se"] = float(np.sqrt(p * (1 - p) / R))
        res[f"{k}_width"] = float(np.median(wid[k]))
    for k in peek:
        p = float(np.mean(peek[k]))
        res[f"{k}_peek_cov"] = p
        res[f"{k}_peek_cov_se"] = float(np.sqrt(p * (1 - p) / R))
    res["sec"] = round(time.time() - t0, 1)
    print(json.dumps(res), flush=True)
    return res


def conditions():
    out = []
    for diss in (1.0, 3.0, 6.0):
        out.append((f"drag_diss{diss:g}",
                    lambda rng, n, d=diss: work_drag(rng, d, n),
                    lambda rng, n, d=diss: work_drag(rng, d, n), 0.0))
    for k1, tau in ((10.0, 1.0), (100.0, 0.1)):
        out.append((f"stiff_k{k1:g}_tau{tau:g}",
                    lambda rng, n, a=k1, t=tau: work_stiff(rng, 1.0, a, t, n),
                    lambda rng, n, a=k1, t=tau: work_stiff(rng, a, 1.0, t, n),
                    0.5 * np.log(k1)))
    return out


if __name__ == "__main__":
    outp = sys.argv[1] if len(sys.argv) > 1 else "d106i_results.json"
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    results = {}
    for c in conditions():
        if only and c[0] not in only:
            continue
        results[c[0]] = run(*c, R)
    with open(outp, "w") as fp:
        json.dump({"results": results}, fp, indent=1)

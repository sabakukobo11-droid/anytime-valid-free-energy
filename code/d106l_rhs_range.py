"""D106l: RHS 2026 Theorem 3 の「既知の範囲」への感度（2026-12-09・第三者監査の指摘への対応）
引きずるトラップで、範囲を 平均 ± kσ（k = 5, 6, 8）にしたときの RHS の幅と被覆（順方向 2N=400 本、R=200）。
1本が範囲の外に出る確率は k=5 で 5.7e-7（400本で 2.3e-4）、k=8 で 1.2e-15。
rhs_interval は d106e_vs_rhs2026.py と同じ（d106e は読み込むと計算を始めるので写している）。
"""
import numpy as np
import json
import sys

ALPHA = 0.05
N, R = 200, 200


def rhs_interval(W, wmin, wmax):
    n = len(W)
    d = ALPHA / 2; eta = ALPHA / 2
    m = wmin
    em_max = 0.0 if not np.isfinite(wmax) else np.exp(-(wmax - m))
    Y = np.exp(-(W - m))
    Yb = Y.mean(); s = Y.std()
    Rg = 1.0 - em_max
    psi = s * np.sqrt(2 * np.log(3 / d) / n) + Rg * 3 * np.log(3 / d) / n
    up1 = m - np.log(Yb - psi) if Yb > psi else np.inf
    lo1 = m - np.log(Yb + psi)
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


out = {}
for diss in (1.0, 3.0, 6.0):
    rng = np.random.default_rng([1071, int(diss)])
    s = np.sqrt(2 * diss)
    W = rng.normal(diss, s, (R, 2 * N))
    for k in (5, 6, 8):
        lo_hi = [rhs_interval(W[r], diss - k * s, diss + k * s) for r in range(R)]
        w = np.array([u - l for l, u in lo_hi]); cov = np.array([l <= 0 <= u for l, u in lo_hi])
        key = f"drag_diss{diss:g}_k{k}"
        out[key] = {"width_median": float(np.median(w)), "cov": float(cov.mean())}
        print(key, json.dumps(out[key]), flush=True)
with open(sys.argv[1] if len(sys.argv) > 1 else "d106l_results.json", "w") as fp:
    json.dump(out, fp, indent=1)

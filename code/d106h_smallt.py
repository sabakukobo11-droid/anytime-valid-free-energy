"""D106h 補足: 図1の小さい t を、広げた格子で計算し直す（2026-12-09・第三者監査の指摘 2-1）

d106h の初回の実行は候補格子を ΔF±4 に限っていたため、本数が少ないと AV-BAR の区間の端が格子の端で切れていた。
ここでは d106h と同じ乱数の種・同じデータの列で、最初の TMAX 組だけ AV-BAR を広げた格子（make_grid）で計算し直す。
TMAX 組までの AV-BAR の状態はその組までのデータだけで決まるので、t ≤ TMAX の幅は全体を回し直した場合と同じになる。
つなぎ目の t = TMAX で初回の実行の幅と一致すれば、それより先は格子の打ち切りの影響がない。
条件ごとに結果を保存する。
"""
import numpy as np
import json
import os
import sys
import d106h_stopping_v2 as h

TMAX = 400
L = TMAX // h.LOOK


def run(name, gen_f, gen_r, df, target, R):
    h.rng = np.random.default_rng([1068, sum(map(ord, name))])
    grid = h.make_grid(df)
    old_grid = np.arange(df - 4.0, df + 4.0, 0.01)
    lo = np.empty((R, L)); hi = np.empty((R, L))
    edge_old = np.zeros(L)
    saved = h.NMAX
    for r in range(R):
        wf = gen_f(h.NMAX); wr = gen_r(h.NMAX)  # d106h と同じ順に乱数を引く
        h.NMAX = TMAX
        p = h.av_bar_path(wf, wr, grid)
        h.NMAX = saved
        lo[r], hi[r] = p[:, 0], p[:, 1]
        edge_old += (lo[r] <= old_grid[0] + 1e-9) | (hi[r] >= old_grid[-1] - 1e-9)
    w = hi - lo
    return {"cond": name, "R": R, "TMAX": TMAX,
            "av_width_median_by_n": [float(np.nanmedian(w[:, j])) for j in range(L)],
            "frac_beyond_old_grid_by_n": [float(x / R) for x in edge_old],
            "av_cov_by_n": [float(((lo[:, j] <= df) & (df <= hi[:, j])).mean()) for j in range(L)]}


if __name__ == "__main__":
    outp = sys.argv[1] if len(sys.argv) > 1 else "d106h_smallt.json"
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for c in h.conditions():
        if c[0] in res:
            continue
        res[c[0]] = run(*c, R)
        r = res[c[0]]
        print(c[0], "t=20 width", round(r["av_width_median_by_n"][0], 3),
              "t=400 width", round(r["av_width_median_by_n"][-1], 3),
              "beyond old grid t=20/100/200/400:",
              [round(r["frac_beyond_old_grid_by_n"][j], 3) for j in (0, 4, 9, L - 1)], flush=True)
        with open(outp, "w") as fp:
            json.dump(res, fp, indent=1)

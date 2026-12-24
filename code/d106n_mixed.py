"""D106n: grid implementation of the mixed AV-BAR (Fermi + Metropolis statistics), Sec. II D.

For each candidate x on a grid and each side (+/-):
  Fermi part     M±_t(x) = mean_k prod_{i<=t} (1 ± c_k D_i(x)),   D_i(x) = f(W_F,i - x) - f(W_R,i + x)
  Metropolis part N±_t(x) = prod_{i<=t} (1 ± lam_i E_i(x)),        E_i(x) = m(W_F,i - x) - m(W_R,i + x)
  f(z) = 1/(1+e^z),  m(z) = min(1, e^-z),  c_k = 0.02..0.98 (25 values)
  lam_i = min(0.99, sqrt(2 log(2/alpha) / (v_{i-1} i log(1+i))))  -- predictable plug-in bet that
          uses pairs 1..i-1 only and does not depend on x; v_{i-1} is a running variance of E at the
          BAR estimate from earlier pairs (updated after each of the first 20 pairs, then every 20).
  x is rejected once (M±_t + N±_t)/2 >= 2/alpha on either side (Ville's inequality, alpha/2 per side).
Both parts are monotone in x, so the accepted set is an interval.

paths() returns, every `look` pairs, the intervals of three procedures:
  "fermi"      the AV-BAR of versions <= 1.3 (Fermi part only, threshold 2/alpha per side)
  "metropolis" the Metropolis part only
  "mixed"      the average of the two (the default from version 1.4)
The package src/avbar computes the same "mixed" interval with exact endpoints (bisection).
"""
import numpy as np

ALPHA = 0.05
C_GRID = np.linspace(0.02, 0.98, 25)
LOOK = 20
LAM_MAX = 0.99


def fermi(z):
    return 0.5 * (1.0 - np.tanh(z / 2.0))


def metro(z):
    return np.exp(-np.maximum(z, 0.0))


def bar_point(wf, wr):
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (fermi(wf - mid) - fermi(wr + mid)).sum() > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def bets(wf, wr, n, alpha=ALPHA, update=LOOK):
    """Predictable Metropolis bets lam_1..lam_n (lam_t uses pairs before t only)."""
    lam = np.empty(n)
    xhat, s, ss = 0.0, 0.0, 0.0
    lvl = np.log(2 / alpha)
    for t in range(n):
        k = t + 1
        mean = s / t if t else 0.0
        v = (0.25 + ss - (s * mean if t else 0.0)) / k
        lam[t] = min(LAM_MAX, np.sqrt(2 * lvl / (v * k * np.log(1 + k))))
        if t < update or (t + 1) % update == 0:     # centre from pairs 1..t+1 (used for later bets)
            xhat = bar_point(wf[:t + 1], wr[:t + 1])
        e = metro(wf[t] - xhat) - metro(wr[t] + xhat)
        s += e
        ss += e * e
    return lam


def paths(wf, wr, grid, n, look=LOOK, alpha=ALPHA):
    G = len(grid)
    cp = np.zeros((G, len(C_GRID)))
    cm = np.zeros((G, len(C_GRID)))
    mp = np.zeros(G)
    mm = np.zeros(G)
    lam = bets(wf, wr, n, alpha)
    lvl = np.log(2 / alpha)
    rej = {k: np.zeros(G, bool) for k in ("fermi", "metropolis", "mixed")}
    out = {k: [] for k in rej}
    for t in range(n):
        d = fermi(wf[t] - grid) - fermi(wr[t] + grid)
        cp += np.log1p(C_GRID[None, :] * d[:, None])
        cm += np.log1p(-C_GRID[None, :] * d[:, None])
        tp = cp.max(1)
        kp = tp + np.log(np.mean(np.exp(cp - tp[:, None]), 1))
        tm = cm.max(1)
        km = tm + np.log(np.mean(np.exp(cm - tm[:, None]), 1))
        e = metro(wf[t] - grid) - metro(wr[t] + grid)
        mp += np.log1p(lam[t] * e)
        mm += np.log1p(-lam[t] * e)
        rej["fermi"] |= (kp >= lvl) | (km >= lvl)
        rej["metropolis"] |= (mp >= lvl) | (mm >= lvl)
        hp = np.logaddexp(kp, mp) - np.log(2)
        hm = np.logaddexp(km, mm) - np.log(2)
        rej["mixed"] |= (hp >= lvl) | (hm >= lvl)
        if (t + 1) % look == 0:
            for k, r in rej.items():
                ok = np.flatnonzero(~r)
                out[k].append((grid[ok[0]], grid[ok[-1]]) if ok.size else (np.nan, np.nan))
    return {k: np.array(v) for k, v in out.items()}

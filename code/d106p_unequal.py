"""Independent implementation of AV-BAR with unequal numbers of forward and reverse work values
(blocks), written before the package version and used by the tests to check it; also used by
d106p_eval.py.  M is an optional shift (M = 0 in the package; M = ln(n_F/n_R) was tested and is
wider, see the manuscript).

Block i = one reverse value and k_i forward values (k_i fixed in advance from the counts).
D_i(x) = mean_F g(W_F - x + M) - e^{-M} g(W_R + x - M)  (mean zero at dF, increasing in x).
Assumes n_F >= n_R (otherwise swap the roles and negate).
"""
import numpy as np

FERMI = lambda z: 0.5 * (1.0 - np.tanh(np.asarray(z, float) / 2.0))  # noqa: E731
METRO = lambda z: np.exp(-np.maximum(np.asarray(z, float), 0.0))      # noqa: E731
BETS = np.linspace(0.02, 0.98, 25)[:, None]
LAM_MAX = 0.99


def blocks(nf, nr):
    """index of the block each forward value belongs to (Bresenham split, value-independent)."""
    edges = np.floor(np.arange(nr + 1) * nf / nr).astype(int)
    return np.repeat(np.arange(nr), np.diff(edges)), np.diff(edges)


def stat(g, wf, wr, x, M, bid, cnt):
    a = np.bincount(bid, weights=g(wf - x + M), minlength=len(wr)) / cnt
    return a - np.exp(-M) * g(wr + x - M)


def bar_root(wf, wr, M):
    lo, hi = -60.0 + min(wf.min(), -wr.max()), 60.0 + max(wf.max(), -wr.min())
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if FERMI(wf - m + M).mean() - np.exp(-M) * FERMI(wr + m - M).mean() > 0:
            hi = m
        else:
            lo = m
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def bar_asym(wf, wr, M, z=1.959963984540054):
    x = bar_root(wf, wr, M)
    a = FERMI(wf - x + M)
    b = np.exp(-M) * FERMI(wr + x - M)
    deriv = np.mean(a * (1 - a)) + np.exp(-M) * np.mean(FERMI(wr + x - M) * (1 - FERMI(wr + x - M)))
    se = np.sqrt(a.var() / len(wf) + b.var() / len(wr)) / deriv
    return x, 2 * z * se


def metro_bets(wf, wr, M, bid, cnt, alpha, every=20):
    nr = len(wr)
    lam = np.empty(nr)
    lvl = np.log(2 / alpha)
    s = ss = 0.0
    xhat = 0.0
    cum = np.concatenate([[0], np.cumsum(cnt)])
    for t in range(nr):
        k = t + 1
        mean = s / t if t else 0.0
        v = (0.25 + ss - s * mean) / k
        lam[t] = np.sqrt(2 * lvl / (v * k * np.log1p(k)))
        if t < every or (t + 1) % every == 0:
            xhat = bar_root(wf[:cum[t + 1]], wr[:t + 1], M)
        e = METRO(wf[cum[t]:cum[t + 1]] - xhat + M).mean() - np.exp(-M) * METRO(wr[t] + xhat - M)
        s += e
        ss += e * e
    return lam


def make(wf, wr, alpha=0.05, M=0.0, method="fermi"):
    """returns functions up(x), dn(x): max_s log wealth; and n blocks."""
    bid, cnt = blocks(len(wf), len(wr))
    # D in [-e^{-M}, 1] for M >= 0;  [-e^{-M}, 1] always since g <= 1: + side needs lam <= e^{M}, - side lam <= 1
    cap_p, cap_m = np.exp(M), 1.0
    lam = metro_bets(wf, wr, M, bid, cnt, alpha) if method == "mixed" else None

    def side(x, sgn):
        cap = cap_p if sgn > 0 else cap_m
        d = stat(FERMI, wf, wr, x, M, bid, cnt)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            lt = np.log1p(sgn * cap * BETS * d[None, :])
        if np.isnan(lt).any() or np.isposinf(lt).any():
            return np.inf
        cum = np.cumsum(lt, axis=1)
        top = cum.max(axis=0)
        mix = top + np.log(np.mean(np.exp(cum - top), axis=0))
        if lam is not None:
            e = stat(METRO, wf, wr, x, M, bid, cnt)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                le = np.log1p(sgn * np.minimum(lam, LAM_MAX * cap) * e)
            if np.isnan(le).any():
                return np.inf
            mix = np.logaddexp(mix, np.cumsum(le)) - np.log(2)
        return float(mix.max())
    return (lambda x: side(x, 1.0)), (lambda x: side(x, -1.0))


def interval(wf, wr, alpha=0.05, M=0.0, method="fermi", tol=1e-4):
    up, dn = make(wf, wr, alpha, M, method)
    lvl = np.log(2 / alpha)
    c = bar_root(wf, wr, M)

    def end(f, d):  # d=+1 upper end (f increasing), -1 lower end
        acc = c
        if f(acc) >= lvl:
            return np.nan
        step = 0.5
        while f(acc + d * step) < lvl:
            acc = acc + d * step
            step *= 2
            if step > 1e4:
                return d * np.inf
        rej = acc + d * step
        while abs(rej - acc) > tol:
            m = 0.5 * (acc + rej)
            if f(m) < lvl:
                acc = m
            else:
                rej = m
        return acc
    return end(dn, -1), end(up, +1), up, dn

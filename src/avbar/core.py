"""Anytime-valid confidence sequences for free-energy differences.

All work values are in units of kT unless ``kT`` is given, in which case inputs are
divided by ``kT`` and outputs are multiplied by it.

Two constructions are provided.

``av_bar``  (forward/reverse work in pairs or blocks)
    D_i(x) = f(W_F,i - x) - f(W_R,i + x),  f(z) = 1 / (1 + e^z),  D_i in [-1, 1].
    By the Crooks theorem E[D_i(dF)] = 0.  For a fixed grid of betting fractions c_k,
    M+_t(x) = mean_k prod_{i<=t} (1 + c_k D_i(x)) and M-_t(x) (with -c_k) are nonnegative
    martingales at x = dF.  The confidence set after t pairs is
        C_t = {x : max_{s<=t} M+_s(x) < 2/alpha  and  max_{s<=t} M-_s(x) < 2/alpha},
    which satisfies P(dF in C_t for all t) >= 1 - alpha (Ville's inequality, alpha/2 per side).
    D_i(x) is increasing in x, so max_s M+_s is increasing and max_s M-_s decreasing in x;
    C_t is therefore an interval (lower, upper), and its ends are found by bisection
    (no grid is needed).  This is ``method="fermi"`` (versions <= 0.1.1).

    ``method="mixed"`` (default from 0.2.0) adds a second statistic built on the Metropolis
    function m(z) = min(1, e^-z), which also satisfies m(z) = e^-z m(-z), so that
    E_i(x) = m(W_F,i - x) - m(W_R,i + x) has mean zero at x = dF.  When the work values
    are tightly spread, E gives about twice the log-wealth gain per pair of D, the largest
    possible for statistics of this form.  Its bets lam_i in [0, 0.99] use only pairs
    1..i-1 and do not depend on x (predictable plug-in of Waudby-Smith and Ramdas), so
    N+_t(x) = prod (1 + lam_i E_i(x)) is increasing and N-_t(x) decreasing in x.  Each side
    uses the average (M+_t + N+_t)/2 (resp. (M-_t + N-_t)/2), which is again a nonnegative
    martingale at dF and monotone in x; the confidence set is an interval with the same
    guarantee.  It is much narrower than ``"fermi"`` when the work spread is small
    (well-overlapping states) and a few per cent wider when it is large.

    Unequal numbers (from 0.3.0): the values are grouped into blocks, each with one value of
    the scarcer direction and about r values of the other (r = ``ratio``, by default the
    ratio of the numbers given; block i takes values floor((i-1) r) .. floor(i r) - 1 of the
    longer direction, in the order given).  In D_i (and E_i) each term is replaced by its
    mean over the block; for any function with g(z) = e^-z g(-z) the block statistic again
    has mean zero at dF, lies in [-1, 1] and increases with x, so everything above holds
    with "pair" read as "block".  The guarantee over time requires the grouping to be fixed
    before the values in a block are seen, e.g. a ratio of forward to reverse runs chosen
    in advance (pass ``ratio`` explicitly when monitoring a growing data set).

``je``  (Jarzynski e-values)
    E_F,i(x) = exp(-(W_F,i - x)) has mean one at x = dF (Jarzynski equality); likewise
    E_R,i(x) = exp(-(W_R,i + x)) for reverse work.  The forward mixture gives the upper end,
    the reverse mixture the lower end.  With forward work only, a one-sided upper bound at
    level alpha is returned (threshold 1/alpha).

Assumptions: equilibrium initial states, independent trajectories (more generally, each
new work value has its stated distribution given the earlier ones), and the Crooks relation
p_F(W) / p_R(-W) = exp(W - dF).  The guarantee holds for any stopping rule, including rules
that depend on the running interval.

Reference: Sabaku Kobo, "Anytime-valid confidence sequences for free-energy differences
from nonequilibrium work", Zenodo (2026), doi:10.5281/zenodo.25069554.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
import math
from fractions import Fraction

import numpy as np

__all__ = ["Interval", "av_bar", "av_bar_path", "je", "bar_estimate", "metropolis_bets", "DEFAULT_BETS", "METHODS"]

DEFAULT_BETS = np.linspace(0.02, 0.98, 25)
METHODS = ("mixed", "fermi")
_LAM_MAX = 0.99      # largest Metropolis bet
_LAM_UPDATE = 20     # pairs between updates of the centre used for the bet size


@dataclass(frozen=True)
class Interval:
    """A confidence interval for dF. ``lower``/``upper`` may be -inf/+inf.

    If ``lower > upper`` the confidence set is empty (``empty`` is True): no value of dF is
    consistent with the data at level alpha. Under the assumptions this happens with
    probability at most alpha; otherwise it indicates that the assumptions fail (for
    example, correlated trajectories or non-equilibrium initial states)."""

    lower: float
    upper: float
    n: int
    alpha: float

    @property
    def empty(self) -> bool:
        return self.lower > self.upper

    @property
    def width(self) -> float:
        return 0.0 if self.empty else self.upper - self.lower

    def contains(self, x: float) -> bool:
        return self.lower <= x <= self.upper

    def __iter__(self):
        return iter((self.lower, self.upper))


def _fermi(z):
    return 0.5 * (1.0 - np.tanh(np.asarray(z, float) / 2.0))


def _metropolis(z):
    return np.exp(-np.maximum(np.asarray(z, float), 0.0))


def _bar_root(wf, wr, shift=True):
    """BAR estimate: root of mean f(M + W_F - x) = e^-M mean f(-M + W_R + x), i.e.
    sum f(M + W_F - x) = sum f(-M + W_R + x), with M = ln(n_F/n_R) (shift=True) or M = 0
    (shift=False: the root of the mean of the block statistic, used as the centre for bets)."""
    lo, hi = -50.0 + min(wf.min(), -wr.max()), 50.0 + max(wf.max(), -wr.min())
    sh = np.log(wf.size / wr.size) if shift else 0.0
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if _fermi(wf - m + sh).mean() - np.exp(-sh) * _fermi(wr + m - sh).mean() > 0:
            hi = m
        else:
            lo = m
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def _blocks(nf, nr, ratio=None):
    """Grouping into blocks: returns (block index of each used forward value, of each used
    reverse value, number of blocks).  ratio = planned n_F/n_R (default: nf/nr)."""
    r = Fraction(nf, nr) if ratio is None else Fraction(ratio).limit_denominator(10 ** 6)
    if r <= 0:
        raise ValueError("ratio must be positive")
    f_long = r >= 1
    q = r if f_long else 1 / r                       # values of the longer side per block
    n_long, n_short = (nf, nr) if f_long else (nr, nf)
    nb = min(n_short, math.ceil(Fraction(n_long + 1) / q) - 1)   # complete blocks: floor(nb q) <= n_long
    edges = np.array([int(i * q) for i in range(nb + 1)])
    if nb == 0:
        raise ValueError("not enough work values for one block")
    long_idx = np.repeat(np.arange(nb), np.diff(edges))
    short_idx = np.arange(nb)
    return (long_idx, short_idx, nb) if f_long else (short_idx, long_idx, nb)


def _block_mean(v, idx, nb):
    return np.bincount(idx, weights=v, minlength=nb) / np.bincount(idx, minlength=nb)


def metropolis_bets(wf, wr, alpha, ratio=None):
    """Predictable bets for the Metropolis statistic (work in kT), one per block (pair).

    lam_t = min(0.99, sqrt(2 log(2/alpha) / (v_{t-1} t log(1 + t)))), where v_{t-1} is a
    running variance of E_i at the BAR estimate from blocks 1..i (updated after each of the
    first 20 blocks, then every 20 blocks).  lam_t uses blocks 1..t-1 only and does not
    depend on the candidate dF.
    """
    bf, br, n = _blocks(wf.size, wr.size, ratio)
    wf, wr = wf[:bf.size], wr[:br.size]
    ef = np.searchsorted(bf, np.arange(n), side="right")   # values used up to block t
    er = np.searchsorted(br, np.arange(n), side="right")
    lam = np.empty(n)
    lvl = np.log(2.0 / alpha)
    xhat, s, ss = 0.0, 0.0, 0.0
    for t in range(n):
        k = t + 1
        mean = s / t if t else 0.0
        v = (0.25 + ss - s * mean) / k
        lam[t] = min(_LAM_MAX, np.sqrt(2.0 * lvl / (v * k * np.log1p(k))))
        if t < _LAM_UPDATE or (t + 1) % _LAM_UPDATE == 0:   # centre from blocks 1..t+1
            xhat = _bar_root(wf[:ef[t]], wr[:er[t]], shift=False)
        f0 = ef[t - 1] if t else 0
        r0 = er[t - 1] if t else 0
        e = _metropolis(wf[f0:ef[t]] - xhat).mean() - _metropolis(wr[r0:er[t]] + xhat).mean()
        s += e
        ss += e * e
    return lam


def _as_work(w, kT):
    w = np.asarray(w, dtype=float).ravel()
    if w.size == 0:
        raise ValueError("empty work array")
    if not np.all(np.isfinite(w)):
        raise ValueError("work values must be finite")
    return w / kT


def _finish(lower, upper, n, alpha):
    iv = Interval(float(lower), float(upper), int(n), float(alpha))
    if iv.empty:
        warnings.warn("the confidence set is empty: no dF is consistent with the data at level "
                      "alpha. Under the assumptions this has probability <= alpha; check that "
                      "trajectories are independent and start from equilibrium.",
                      RuntimeWarning, stacklevel=3)
    return iv


def _check(alpha, bets):
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    bets = np.asarray(bets, dtype=float).ravel()
    if bets.size == 0 or np.any(bets <= 0.0) or np.any(bets >= 1.0):
        raise ValueError("betting fractions must lie in (0, 1)")
    return bets


def _max_log_mixture(log_terms_fn, x, bets):
    """max over s of log( mean_k prod_{i<=s} term_k,i(x) ) for scalar x."""
    with np.errstate(over="ignore", invalid="ignore"):
        lt = log_terms_fn(x)                   # shape (K, t)
    # an infinite (or undefined) log factor means the wealth is unbounded: reject
    if np.isnan(lt).any() or np.isposinf(lt).any():
        return float("inf")
    cum = np.cumsum(lt, axis=1)                # log prod up to s, per bet
    top = cum.max(axis=0)
    mix = top + np.log(np.mean(np.exp(cum - top), axis=0))
    return float(mix.max())


def _root(fn, level, increasing, start, iters=60, tol=1e-9):
    """Boundary of {x : fn(x) < level} for monotone fn.

    increasing=True: returns sup{x : fn(x) < level} (+inf if never reached).
    increasing=False: returns inf{x : fn(x) < level} (-inf if never reached).
    """
    sgn = 1.0 if increasing else -1.0
    # find a bracket: a point where fn < level and a point where fn >= level
    lo = start
    step = 1.0
    if fn(lo) >= level:                        # move into the accepted region
        for _ in range(200):
            lo -= sgn * step
            step *= 2.0
            if fn(lo) < level:
                break
        else:
            return float("nan")                # every value rejected (should not happen)
    hi, step = lo, 1.0
    for _ in range(200):
        hi += sgn * step
        step *= 2.0
        if fn(hi) >= level:
            break
        if abs(hi) > 1e6:
            return sgn * float("inf")
    a, b = (lo, hi) if increasing else (hi, lo)
    for _ in range(iters):
        m = 0.5 * (a + b)
        inside = fn(m) < level
        if increasing:
            a, b = (m, b) if inside else (a, m)
        else:
            a, b = (a, m) if inside else (m, b)
        if b - a < tol:
            break
    return a if increasing else b


def bar_estimate(w_forward, w_reverse, kT=1.0):
    """BAR point estimate of dF: root of sum f(M + W_F - x) = sum f(-M + W_R + x),
    M = ln(n_F/n_R) (M = 0 for equal numbers)."""
    wf, wr = _as_work(w_forward, kT), _as_work(w_reverse, kT)
    return float(_bar_root(wf, wr) * kT)


def av_bar(w_forward, w_reverse, alpha=0.05, kT=1.0, bets=DEFAULT_BETS, method="mixed",
           ratio=None) -> Interval:
    """Anytime-valid BAR interval after all pairs (blocks) given.

    With equal numbers, ``w_forward[i]`` and ``w_reverse[i]`` form pair i; any pairing that
    does not depend on the work values (e.g. order of collection) is valid.  With unequal
    numbers the values are grouped into blocks (see the module docstring); ``ratio`` is the
    planned number of forward per reverse values (default: the ratio of the numbers given;
    values that do not complete a block are not used).  The interval is valid
    simultaneously for every prefix of the blocks, so it may be recomputed as data arrive
    and sampling may stop at any time.  ``method`` is ``"mixed"`` (default) or ``"fermi"``
    (the construction of versions <= 0.1.1); see the module docstring.
    ``Interval.n`` is the number of pairs (blocks) used.
    """
    bets = _check(alpha, bets)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    wf, wr = _as_work(w_forward, kT), _as_work(w_reverse, kT)
    r = Fraction(wf.size, wr.size) if ratio is None else Fraction(ratio).limit_denominator(10 ** 6)
    bf, br, nb = _blocks(wf.size, wr.size, r)
    wf, wr = wf[:bf.size], wr[:br.size]
    paired = bf.size == nb and br.size == nb
    level = np.log(2.0 / alpha)
    c = bets[:, None]

    def bstat(g, x):
        if paired:
            return g(wf - x) - g(wr + x)
        return _block_mean(g(wf - x), bf, nb) - _block_mean(g(wr + x), br, nb)

    def d(x):
        return bstat(_fermi, x)

    if method == "fermi":
        up = lambda x: _max_log_mixture(lambda y: np.log1p(c * d(y)[None, :]), x, bets)   # noqa: E731
        dn = lambda x: _max_log_mixture(lambda y: np.log1p(-c * d(y)[None, :]), x, bets)  # noqa: E731
    else:
        lam = metropolis_bets(wf, wr, alpha, ratio=r)

        def side(x, sgn):
            with np.errstate(over="ignore", invalid="ignore"):
                lt = np.log1p(sgn * c * d(x)[None, :])
                le = np.log1p(sgn * lam * bstat(_metropolis, x))
            if np.isnan(lt).any() or np.isposinf(lt).any() or np.isnan(le).any():
                return float("inf")
            cum = np.cumsum(lt, axis=1)
            top = cum.max(axis=0)
            mix_f = top + np.log(np.mean(np.exp(cum - top), axis=0))
            mix = np.logaddexp(mix_f, np.cumsum(le)) - np.log(2.0)
            return float(mix.max())

        up = lambda x: side(x, 1.0)    # noqa: E731
        dn = lambda x: side(x, -1.0)   # noqa: E731
    start = bar_estimate(wf, wr)
    upper = _root(up, level, increasing=True, start=start)
    lower = _root(dn, level, increasing=False, start=start)
    return _finish(lower * kT, upper * kT, nb, alpha)


def av_bar_path(w_forward, w_reverse, alpha=0.05, kT=1.0, bets=DEFAULT_BETS, every=1, method="mixed",
                ratio=None):
    """AV-BAR intervals after every ``every`` pairs (blocks); returns a list of Interval.

    All prefixes use the same grouping into blocks (``ratio``, default: the ratio of the
    numbers given).  Cost grows quadratically with the number of inspections times the data
    length; use ``every`` > 1 for long series.
    """
    wf, wr = np.asarray(w_forward, float).ravel(), np.asarray(w_reverse, float).ravel()
    r = Fraction(wf.size, wr.size) if ratio is None else Fraction(ratio).limit_denominator(10 ** 6)
    bf, br, nb = _blocks(wf.size, wr.size, r)
    ef = np.searchsorted(bf, np.arange(nb), side="right")
    er = np.searchsorted(br, np.arange(nb), side="right")
    ns = list(range(every, nb + 1, every))
    if not ns or ns[-1] != nb:
        ns.append(nb)
    return [av_bar(wf[:ef[n - 1]], wr[:er[n - 1]], alpha=alpha, kT=kT, bets=bets, method=method, ratio=r)
            for n in ns]


def je(w_forward, w_reverse=None, alpha=0.05, kT=1.0, bets=DEFAULT_BETS) -> Interval:
    """Jarzynski e-value confidence interval.

    With both directions: two-sided interval (alpha/2 per side; the samples need not be
    paired or of equal size).  With forward work only: one-sided upper bound at level alpha
    (``lower`` is -inf).
    """
    bets = _check(alpha, bets)
    wf = _as_work(w_forward, kT)
    c = bets[:, None]
    two_sided = w_reverse is not None
    level = np.log((2.0 if two_sided else 1.0) / alpha)

    # forward: E_F(x) = exp(-(W_F - x)) increases with x -> upper end
    up = lambda x: _max_log_mixture(                                               # noqa: E731
        lambda y: np.log1p(c * (np.exp(-(wf - y))[None, :] - 1.0)), x, bets)
    start = -np.log(np.mean(np.exp(-(wf - wf.min())))) + wf.min()   # exponential average
    upper = _root(up, level, increasing=True, start=start)
    lower = -np.inf
    n = int(wf.size)
    if two_sided:
        wr = _as_work(w_reverse, kT)
        dn = lambda x: _max_log_mixture(                                           # noqa: E731
            lambda y: np.log1p(c * (np.exp(-(wr + y))[None, :] - 1.0)), x, bets)
        start_r = np.log(np.mean(np.exp(-(wr - wr.min())))) - wr.min()
        lower = _root(dn, level, increasing=False, start=start_r)
        n = int(min(wf.size, wr.size))
    return _finish(lower * kT, upper * kT, n, alpha)

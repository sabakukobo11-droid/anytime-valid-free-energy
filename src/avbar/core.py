"""Anytime-valid confidence sequences for free-energy differences.

All work values are in units of kT unless ``kT`` is given, in which case inputs are
divided by ``kT`` and outputs are multiplied by it.

Two constructions are provided.

``av_bar``  (paired forward/reverse work, equal numbers)
    D_i(x) = f(W_F,i - x) - f(W_R,i + x),  f(z) = 1 / (1 + e^z),  D_i in [-1, 1].
    By the Crooks theorem E[D_i(dF)] = 0.  For a fixed grid of betting fractions c_k,
    M+_t(x) = mean_k prod_{i<=t} (1 + c_k D_i(x)) and M-_t(x) (with -c_k) are nonnegative
    martingales at x = dF.  The confidence set after t pairs is
        C_t = {x : max_{s<=t} M+_s(x) < 2/alpha  and  max_{s<=t} M-_s(x) < 2/alpha},
    which satisfies P(dF in C_t for all t) >= 1 - alpha (Ville's inequality, alpha/2 per side).
    D_i(x) is increasing in x, so max_s M+_s is increasing and max_s M-_s decreasing in x;
    C_t is therefore an interval (lower, upper), and its ends are found by bisection
    (no grid is needed).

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

import numpy as np

__all__ = ["Interval", "av_bar", "av_bar_path", "je", "bar_estimate", "DEFAULT_BETS"]

DEFAULT_BETS = np.linspace(0.02, 0.98, 25)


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
    """Equal-size BAR point estimate of dF (root of sum f(W_F - x) = sum f(W_R + x))."""
    wf, wr = _as_work(w_forward, kT), _as_work(w_reverse, kT)
    lo, hi = -50.0 + min(wf.min(), -wr.max()), 50.0 + max(wf.max(), -wr.min())
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if _fermi(wf - m).sum() - _fermi(wr + m).sum() > 0:
            hi = m
        else:
            lo = m
        if hi - lo < 1e-12:
            break
    return float(0.5 * (lo + hi) * kT)


def av_bar(w_forward, w_reverse, alpha=0.05, kT=1.0, bets=DEFAULT_BETS) -> Interval:
    """Anytime-valid BAR interval after all pairs given.

    ``w_forward[i]`` and ``w_reverse[i]`` form pair i; any pairing that does not depend on
    the work values (e.g. order of collection) is valid.  The interval is valid
    simultaneously for every prefix of the data, so it may be recomputed as data arrive
    and sampling may stop at any time.
    """
    bets = _check(alpha, bets)
    wf, wr = _as_work(w_forward, kT), _as_work(w_reverse, kT)
    if wf.size != wr.size:
        raise ValueError("av_bar needs equal numbers of forward and reverse work values")
    level = np.log(2.0 / alpha)
    c = bets[:, None]

    def d(x):
        return _fermi(wf - x) - _fermi(wr + x)

    up = lambda x: _max_log_mixture(lambda y: np.log1p(c * d(y)[None, :]), x, bets)   # noqa: E731
    dn = lambda x: _max_log_mixture(lambda y: np.log1p(-c * d(y)[None, :]), x, bets)  # noqa: E731
    start = bar_estimate(wf, wr)
    upper = _root(up, level, increasing=True, start=start)
    lower = _root(dn, level, increasing=False, start=start)
    return _finish(lower * kT, upper * kT, wf.size, alpha)


def av_bar_path(w_forward, w_reverse, alpha=0.05, kT=1.0, bets=DEFAULT_BETS, every=1):
    """AV-BAR intervals after every ``every`` pairs; returns a list of Interval.

    Cost grows quadratically with the number of inspections times the data length; use
    ``every`` > 1 for long series.
    """
    wf, wr = np.asarray(w_forward, float).ravel(), np.asarray(w_reverse, float).ravel()
    if wf.size != wr.size:
        raise ValueError("av_bar_path needs equal numbers of forward and reverse work values")
    ns = list(range(every, wf.size + 1, every))
    if not ns or ns[-1] != wf.size:
        ns.append(wf.size)
    return [av_bar(wf[:n], wr[:n], alpha=alpha, kT=kT, bets=bets) for n in ns]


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

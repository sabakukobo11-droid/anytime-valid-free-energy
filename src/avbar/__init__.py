"""avbar: anytime-valid confidence sequences for free-energy differences from nonequilibrium work.

Quick start::

    import avbar
    ci = avbar.av_bar(w_forward, w_reverse)          # work in kT
    print(ci.lower, ci.upper)

    ci = avbar.av_bar(w_f_kj, w_r_kj, kT=2.479)      # work in kJ/mol at 298 K

    ci = avbar.av_bar(w_forward_400, w_reverse_100, ratio=4)   # unequal numbers (blocks)

The interval stays valid if it is recomputed after every new pair and sampling stops
at a data-dependent time.  See ``avbar.core`` for the construction and assumptions.
"""
from .core import DEFAULT_BETS, METHODS, Interval, av_bar, av_bar_path, bar_estimate, je, metropolis_bets

__version__ = "0.3.0"
__all__ = ["Interval", "av_bar", "av_bar_path", "je", "bar_estimate", "metropolis_bets", "DEFAULT_BETS", "METHODS",
           "__version__"]

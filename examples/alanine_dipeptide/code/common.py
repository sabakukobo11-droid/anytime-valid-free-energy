# -*- coding: utf-8 -*-
"""Helpers shared by analyze.py: BAR between neighbouring windows, BAR sandwich standard
error, skewness, and the figure."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))   # repository src/ (avbar)
import avbar  # noqa: E402

RES = os.path.join(HERE, "..", "results_dt2fs")   # set by analyze.py
Z95 = 1.959964


def fermi(z):
    return 0.5 * (1.0 - np.tanh(z / 2.0))


def bar_pair(u_fwd, u_rev):
    """BAR for dF between neighbouring windows; u_fwd = U1-U0 on samples of 0, u_rev = U0-U1 on 1."""
    lo, hi = -50.0, 50.0
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if fermi(u_fwd - m).sum() - fermi(u_rev + m).sum() > 0:
            hi = m
        else:
            lo = m
    return 0.5 * (lo + hi)


def bar_sandwich(wf, wr):
    d = avbar.bar_estimate(wf, wr)
    a, b = fermi(wf - d), fermi(wr + d)
    deriv = np.mean(a * (1 - a)) + np.mean(b * (1 - b))
    se = math.sqrt((a.var() + b.var()) / len(wf)) / deriv
    return d, se


def skew(x):
    return float(np.mean((x - x.mean()) ** 3) / x.std() ** 3)


def figure(summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(summaries), figsize=(3.4 * len(summaries), 2.8), sharex=False)
    axes = np.atleast_1d(axes)
    titles = {"easy": r"(a) $\phi_0$: $-150^\circ\to-70^\circ$", "hard": r"(b) $\phi_0$: $-70^\circ\to+60^\circ$"}
    for ax, s in zip(axes, summaries):
        t = np.array([x["t"] for x in s["long"]])
        av = np.array([x["av"] for x in s["long"]])
        br = np.array([x["bar"] for x in s["long"]])
        ref = s["ref_dF_kT"]
        ax.fill_between(t, av[:, 0] - ref, av[:, 1] - ref, color="#9ecae1", lw=0, label="AV-BAR (anytime 95%)")
        ax.plot(t, br[:, 0] - ref, color="#e6550d", lw=1.2, label="BAR (fixed-n 95%)")
        ax.plot(t, br[:, 1] - ref, color="#e6550d", lw=1.2)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("pairs $t$")
        ax.set_title(titles.get(s["system"], s["system"]), fontsize=9)
        lim = 1.2 * max(abs(av[len(av) // 10:, :] - ref).max(), 0.5)
        ax.set_ylim(-lim, lim)
    axes[0].set_ylabel(r"interval $-\ \Delta F_{\rm ref}$  ($k_BT$)")
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RES, "fig_molecular." + ext), dpi=200)

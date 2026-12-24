"""Fig. 1 from the exact-endpoint runs of d106o_exact.py (part H): median AV-BAR width divided by the
median asymptotic BAR width at t = 20 ... 2000 pairs.  Usage: python code/d106o_figure.py paper/fig_width.pdf"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

series = [  # (key, label, color, linestyle, marker)
    ("drag_diss1", r"drag, $1\,k_BT$", "#257de0", "-", "o"),
    ("drag_diss3", r"drag, $3\,k_BT$", "#f47230", "--", "s"),
    ("drag_diss6", r"drag, $6\,k_BT$", "#00b894", "-.", "^"),
    ("stiff_k100_tau0.1", r"stiffening, $k\,1{\to}100$", "#f2a600", ":", "D"),
]
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for key, lab, col, ls, mk in series:
    v = json.load(open(f"results/d106o_H_{key}.json"))
    ratio = [a / b for a, b in zip(v["av_width_median_at_fig_t"], v["bar_width_median_at_fig_t"])]
    ax.plot(v["fig_t"], ratio, color=col, ls=ls, lw=1.4, marker=mk, ms=3.5, label=lab)
ax.axhline(1.78, color="#767676", lw=1.0, ls=(0, (1, 2)))
ax.text(1900, 1.83, "Bonferroni, 100 looks", ha="right", va="bottom", fontsize=7, color="#4a4a4a")
ax.axhline(1.467, color="#767676", lw=1.0, ls=(0, (4, 2)))
ax.text(1900, 1.52, "Pocock, 100 looks", ha="right", va="bottom", fontsize=7, color="#4a4a4a")
ax.set_xscale("log")
ax.set_xlabel("number of pairs $t$")
ax.set_ylabel("median width / BAR width")
ax.set_ylim(1.0, 3.8)
ax.set_xlim(18, 2200)
ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "fig_width.pdf"
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)

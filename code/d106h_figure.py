"""D106h の結果から、本数と幅の比の図（論文 Fig. 1）を作る"""
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = {}
for f in ("results/d106h_part1.json", "results/d106h_part2.json"):
    res.update(json.load(open(f))["results"])
# t ≤ 400 の AV-BAR の幅は、広げた格子で計算し直した d106h_smallt の値に置き換える
# （同じデータ。t ≥ 40 では両者が一致することを確認済み。初回の ±4 の格子は t=20 で区間の端を切っていた）
small = json.load(open("results/d106h_smallt.json"))
for key, v in small.items():
    m = len(v["av_width_median_by_n"])
    res[key]["av_width_median_by_n"][:m] = v["av_width_median_by_n"]

series = [  # (key, label, color, linestyle, marker) — 色は検証済みの分類パレット、印刷用に線種と印も変える
    ("drag_diss1", r"drag, $1\,k_BT$", "#257de0", "-", "o"),
    ("drag_diss3", r"drag, $3\,k_BT$", "#f47230", "--", "s"),
    ("drag_diss6", r"drag, $6\,k_BT$", "#00b894", "-.", "^"),
    ("stiff_k100_tau0.1", r"stiffening, $k\,1{\to}100$", "#f2a600", ":", "D"),
]
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ns = [20 * (j + 1) for j in range(100)]
for key, lab, col, ls, mk in series:
    v = res[key]
    ratio = [a / b for a, b in zip(v["av_width_median_by_n"], v["bar_width_median_by_n"])]
    ax.plot(ns, ratio, color=col, ls=ls, lw=1.4, marker=mk, ms=3.5, markevery=[0, 4, 9, 24, 49, 99], label=lab)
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

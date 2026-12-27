"""Render cumulative human move coverage from the published March predictions."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

with Path("benchmarks/march.csv").open() as source:
    rows = list(csv.DictReader(source))

fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="#f6f8fa")
fig.subplots_adjust(left=.09, right=.94, top=.81, bottom=.18)
fig.text(.09, .885, "How often does the human move appear in the first k predictions?",
         size=15, weight="bold", color="#162f45")
ax.set_facecolor("#f6f8fa")
for name, k, color, style in [("v3", 10, "#97441e", "--"), ("v4", 16, "#006c72", "-")]:
    ranks = [row[name].split() for row in rows]
    values = [sum(row["human"] in moves[:i] for moves, row in zip(ranks, rows)) / len(rows)
              for i in range(1, k+1)]
    ax.plot(range(1, k+1), values, linestyle=style, linewidth=2.5, marker="o",
            markersize=5, color=color, label=name)
    ax.annotate(f"{name}  {values[-1]:.1%}", (k, values[-1]), (9, -4 if k == 16 else -18),
                textcoords="offset points", color=color, weight="bold", size=12)
ax.set(xlim=(.7, 17.8), ylim=(.3, 1), xticks=[1, 3, 5, 7, 10, 13, 16],
       xlabel="Number of ranked moves included (k)")
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.tick_params(length=0, pad=7, colors="#334e60")
ax.xaxis.label.set_color("#334e60")
ax.xaxis.labelpad = 10
ax.spines[:].set_visible(False)
ax.grid(axis="y", color="#d8e1e6")
ax.legend(loc="lower right", frameon=False, fontsize=12)
fig.savefig("benchmarks/coverage.png", dpi=160)

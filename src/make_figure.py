"""make_figure.py: forest plot of the weather effect, from results/*.csv.

x = MAE(autoregression) - MAE(autoregression + weather), in AQI points.
Right of zero = weather helps, left = weather hurts. Bars are 95% block-bootstrap CIs.
Run from the project root:  python src/make_figure.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
R = ROOT / "results"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def take(path, model, dataset, df_filter=None):
    d = pd.read_csv(path)
    d = d[(d.comparison == "ar_w_vs_ar") & (d.scenario == "full")]
    if df_filter is not None:
        d = d[d.dataset == df_filter]
    d = d.assign(model=model, dataset=dataset)
    return d[["city", "model", "dataset", "dMAE", "lo", "hi"]]


parts = [take(R / "forecast_comparisons.csv", "Ridge", "raw"),
         take(R / "forecast_comparisons_qc.csv", "Ridge", "qc")]
gb = R / "forecast_comparisons_gb.csv"
if gb.exists():
    parts += [take(gb, "Gradient boosting", "raw", "raw"), take(gb, "Gradient boosting", "qc", "qc")]
D = pd.concat(parts)
cities = [c for c in ["Thiruvananthapuram", "Kochi", "Ernakulam", "Eloor", "Thrissur",
                      "Kozhikode", "Kannur", "Kollam"] if c in set(D.city)]
combos = [("Ridge", "raw"), ("Ridge", "qc"), ("Gradient boosting", "raw"), ("Gradient boosting", "qc")]
combos = [c for c in combos if ((D.model == c[0]) & (D.dataset == c[1])).any()]
off = np.linspace(-0.27, 0.27, len(combos))

fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=200)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
for i, c in enumerate(cities):
    if i % 2 == 0:
        ax.axhspan(i - 0.5, i + 0.5, color="#f7f7f7", zorder=0)
for j, (m, ds) in enumerate(combos):
    col = BLUE if m == "Ridge" else ORANGE
    for i, c in enumerate(cities):
        r = D[(D.city == c) & (D.model == m) & (D.dataset == ds)]
        if r.empty: continue
        r = r.iloc[0]; y = i + off[j]
        ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(r.dMAE, y, marker="o" if ds == "raw" else "D", ms=6.5,
                mfc=col if ds == "raw" else "white", mec=col, mew=1.6, zorder=3)
ax.axvline(0, color=INK, lw=1.1, zorder=1)
ax.set_yticks(range(len(cities))); ax.set_yticklabels(cities, color=INK, fontsize=10)
ax.invert_yaxis(); ax.set_ylim(len(cities) - 0.5, -0.5)
ax.set_xlabel("MAE gain from adding weather (AQI points)", color=MUTED, fontsize=10)
ax.tick_params(axis="x", colors=MUTED, labelsize=9); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
xl = ax.get_xlim(); span = max(abs(xl[0]), abs(xl[1]))
ax.set_xlim(-span, span)
ax.text(-span * 0.98, -0.62, "weather hurts", color=MUTED, fontsize=9, ha="left", va="bottom")
ax.text(span * 0.98, -0.62, "weather helps", color=MUTED, fontsize=9, ha="right", va="bottom")
handles = [Line2D([], [], color=BLUE, marker="o", mfc=BLUE, lw=1.6, label="Ridge, published data"),
           Line2D([], [], color=BLUE, marker="D", mfc="white", lw=1.6, label="Ridge, QC-masked data"),
           Line2D([], [], color=ORANGE, marker="o", mfc=ORANGE, lw=1.6, label="Gradient boosting, published"),
           Line2D([], [], color=ORANGE, marker="D", mfc="white", lw=1.6, label="Gradient boosting, QC-masked")]
ax.legend(handles=[h for h, c in zip(handles, [("Ridge", "raw"), ("Ridge", "qc"), ("Gradient boosting", "raw"), ("Gradient boosting", "qc")]) if c in combos],
          loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
ax.set_title("Does adding weather improve next-day AQI forecasts?", loc="left", color=INK,
             fontsize=13, fontweight="bold", pad=26)
fig.tight_layout()
(ROOT / "docs").mkdir(exist_ok=True)
fig.savefig(ROOT / "docs" / "weather_effect.png", facecolor="white")
print("Wrote docs/weather_effect.png")

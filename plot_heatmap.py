# plot_heatmap.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from benchmark_data import MODELS, WAPE_MEAN, set_ieee_style

set_ieee_style(plt)

# Exclude MLR Baseline (index 0) since improvement is computed relative to it
eval_models = MODELS[1:]
columns = []
matrix = []

tier_horizon_pairs = [
    ("T1", "1h"), ("T1", "24h"),
    ("T2", "15m"), ("T2", "1h"), ("T2", "24h"),
    ("T3", "15m"), ("T3", "1h"), ("T3", "24h"),
    ("T4", "15m"), ("T4", "1h"), ("T4", "24h"),
]

for tier, horizon in tier_horizon_pairs:
    mlr_val = WAPE_MEAN[tier][horizon][0]
    col_vals = []
    for i in range(1, len(MODELS)):
        val = WAPE_MEAN[tier][horizon][i]
        # Positive % = reduction in WAPE (better than MLR)
        rel_imp = ((mlr_val - val) / mlr_val) * 100.0
        col_vals.append(rel_imp)
    columns.append(f"{tier}\n{horizon}")
    matrix.append(col_vals)

df = pd.DataFrame(np.array(matrix).T, index=eval_models, columns=columns)

fig, ax = plt.subplots(figsize=(7.16, 3.4))
sns.heatmap(
    df,
    ax=ax,
    annot=True,
    fmt="+.1f",
    cmap="RdBu",
    center=0.0,
    vmin=-30,
    vmax=40,
    linewidths=0.6,
    linecolor="white",
    cbar_kws={"label": "WAPE Reduction vs. MLR Baseline (%)", "shrink": 0.9},
    annot_kws={"size": 7.2},
)

# Visual dividers: horizontal between Tabular and Deep Learning; vertical between Tiers
ax.axhline(3, color="black", linewidth=1.8)
for x_pos in [2, 5, 8]:
    ax.axvline(x_pos, color="black", linewidth=1.2, linestyle="--")

ax.set_title("Relative Accuracy Improvement Over MLR Baseline Across Spatial Tiers and Horizons", pad=10, fontweight="bold")
ax.set_xlabel("Spatial Tier & Forecast Horizon")
ax.set_ylabel("")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("fig_relative_improvement_heatmap.pdf", bbox_inches="tight")
plt.savefig("fig_relative_improvement_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
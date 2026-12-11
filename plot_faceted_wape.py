# plot_faceted_wape.py
import numpy as np
import matplotlib.pyplot as plt
from benchmark_data import MODELS, TIER_NAMES, WAPE_MEAN, WAPE_STD, set_ieee_style

set_ieee_style(plt)

# Exclude MLR from bars (show 24h MLR as reference line) or keep all 8; here we plot all 7 ML models
plot_models = MODELS[1:]
short_labels = ["RF", "XGB", "LGBM", "Grid\nTrans.", "Seq2Seq\nLSTM", "Patch\nTST", "Direct\nLSTM"]

horizon_cfg = [
    ("15m", "15-Min", "#a6e3a6"),
    ("1h",  "1-Hour", "#1f78b4"),
    ("24h", "24-Hour", "#92030f"),
]

fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2), sharex=True)
axes = axes.flatten()
x = np.arange(len(plot_models))

for idx, tier in enumerate(["T1", "T2", "T3", "T4"]):
    ax = axes[idx]
    active_horizons = [h for h in horizon_cfg if WAPE_MEAN[tier][h[0]][0] is not None]
    n_h = len(active_horizons)
    width = 0.25 if n_h == 3 else 0.34

    for h_idx, (h_key, h_label, color) in enumerate(active_horizons):
        means = WAPE_MEAN[tier][h_key][1:]
        stds = WAPE_STD[tier][h_key][1:]
        offset = (h_idx - (n_h - 1) / 2) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=2,
            color=color,
            edgecolor="black",
            linewidth=0.4,
            error_kw={"elinewidth": 0.7, "ecolor": "black"},
            label=h_label if idx == 1 else None,  # collect legend once from T2 (has all 3)
        )

    # MLR baseline reference lines
    mlr_lines = [
        ("15m", "15-Min MLR Baseline", "#a6e3a6"),
        ("1h",  "1-Hr MLR Baseline",  "#1f78b4"),
        ("24h", "24-Hr MLR Baseline", "#92030f"),       
    ]

    for h_key, lbl, color in mlr_lines:
        val = WAPE_MEAN[tier][h_key][0]
        if val is not None:
            ax.axhline(
                val,
                color=color,
                linestyle="--",
                linewidth=1.1,
                label=lbl if idx == 1 else None,
            )

    # Vertical divider separating Tabular (0..2) and Deep Learning (3..6)
    ax.axvline(2.5, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title(TIER_NAMES[tier], fontweight="bold", pad=5)
    ax.set_ylabel("WAPE (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)

# Shared top legend
handles, labels = axes[1].get_legend_handles_labels()
order = [0, 3, 1, 4, 2, 5]
handles = [handles[i] for i in order]
labels = [labels[i] for i in order]

fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.suptitle("Cross-Scale Predictive Accuracy (WAPE) Across Forecasting Horizons", y=1.08, fontweight="bold", fontsize=10.5)

plt.tight_layout()
plt.savefig("fig_faceted_wape.pdf", bbox_inches="tight")
plt.savefig("fig_faceted_wape.png", dpi=300, bbox_inches="tight")
plt.show()
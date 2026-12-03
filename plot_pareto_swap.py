# plot_pareto_swap.py
import numpy as np
import matplotlib.pyplot as plt
from adjustText import adjust_text
from benchmark_data import (
    MODELS, MODEL_FAMILY, TIER_NAMES,
    WAPE_MEAN, TRN_LATENCY_24H, MODEL_SIZE_24H, set_ieee_style
)

set_ieee_style(plt)

FAMILY_STYLE = {
    "Linear":        {"color": "#7f7f7f", "marker": "s"},
    "Tabular":       {"color": "#1b9e77", "marker": "o"},
    "Deep Learning": {"color": "#d95f02", "marker": "^"},
}

SHORT_NAMES = {
    "MLR Baseline": "MLR",
    "Random Forest": "RF",
    "XGBoost": "XGB",
    "LightGBM": "LGBM",
    "Grid Transformer": "GridTrans",
    "Seq2Seq LSTM": "Seq2Seq",
    "PatchTST": "PatchTST",
    "Direct LSTM": "DirLSTM",
}


def compute_pareto_front(xs, ys):
    """Returns sorted (x, y) points on the lower-left Pareto frontier (minimize both)."""
    pts = sorted(zip(xs, ys), key=lambda p: (p[0], p[1]))
    front = []
    min_y = float("inf")
    for px, py in pts:
        if py < min_y:
            front.append((px, py))
            min_y = py
    return zip(*front)


fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.4))
axes = axes.flatten()

for idx, tier in enumerate(["T1", "T2", "T3", "T4"]):
    ax = axes[idx]
    xs = TRN_LATENCY_24H[tier]
    ys = WAPE_MEAN[tier]["24h"]
    sizes_mb = MODEL_SIZE_24H[tier]

    # Log-compressed bubble area so 0.04 MB is visible while 810 MB doesn't swallow the plot
    bubble_areas = [35 + 48 * np.log10(s + 1.0) ** 1.6 for s in sizes_mb]

    # Draw Pareto frontier line
    fx, fy = compute_pareto_front(xs, ys)
    ax.plot(
        fx, fy,
        color="black",
        linestyle="--",
        linewidth=1.0,
        alpha=0.75,
        zorder=1,
        label="Pareto Frontier" if idx == 0 else None,
    )

    plotted_families = set()
    texts = []

    for i, model in enumerate(MODELS):
        fam = MODEL_FAMILY[model]
        style = FAMILY_STYLE[fam]
        lbl = fam if (idx == 0 and fam not in plotted_families) else None
        plotted_families.add(fam)

        ax.scatter(
            xs[i], ys[i],
            s=bubble_areas[i],
            c=style["color"],
            marker=style["marker"],
            edgecolors="black",
            linewidths=0.6,
            alpha=0.88,
            zorder=3,
            label=lbl,
        )

        # Annotate model name + size for large outliers
        tag = SHORT_NAMES[model]
        if sizes_mb[i] >= 50:
            tag += f"\n({sizes_mb[i]:.0f} MB)"
        texts.append(ax.text(xs[i], ys[i], tag, fontsize=6.5, zorder=4))

    ax.set_xscale("log")
    ax.set_title(TIER_NAMES[tier], fontweight="bold", pad=5)
    ax.set_xlabel("24-Hr Training Latency (s, log scale)")
    ax.set_ylabel("24-Hr WAPE (%)")
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.margins(x=0.22, y=0.20)

    adjust_text(
        texts,
        x=xs,
        y=ys,
        ax=ax,
        expand=(1.3, 1.4),
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.8),
    )

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
fig.suptitle(
    "24-Hour Accuracy vs. Training Latency & Model Size (Bubble Area ∝ Size in MB)",
    y=1.05,
    fontweight="bold",
    fontsize=10,
)

plt.tight_layout()
plt.savefig("fig_pareto_swap_24h.pdf", bbox_inches="tight")
plt.savefig("fig_pareto_swap_24h.png", dpi=300, bbox_inches="tight")
plt.show()
"""Create manuscript figures from the frozen Phase 2 result artifacts.

This script is intentionally read-only with respect to the result directories.
It writes publication figures below ``paper/figures`` and never refits a model.
Run it from an environment with pandas and matplotlib installed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "results" / "phase2" / "formal_runs" / "phase2_formal_plan_20260813_r2"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

DATASET_LABELS = {
    "ia_corn": "Iowa corn",
    "ia_soybeans": "Iowa soybeans",
    "il_corn": "Illinois corn",
    "il_soybeans": "Illinois soybeans",
}
DATASET_ORDER = list(DATASET_LABELS)
MODEL_ORDER = ["ridge", "random_forest", "extra_trees", "hist_gradient_boosting", "xgboost"]
MODEL_LABELS = {
    "ridge": "Ridge",
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
    "hist_gradient_boosting": "Hist. gradient boosting",
    "xgboost": "XGBoost",
}
COLORS = ["#0077BB", "#33BBEE", "#009988", "#EE7733"]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", format="pdf")
    fig.savefig(OUT / f"{stem}.png", format="png")
    plt.close(fig)


def figure_1_protocol() -> None:
    fig, ax = plt.subplots(figsize=(8.0, 2.2))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.axis("off")
    labels = [
        ("S0", "Random reference", "Interpolation"),
        ("S1", "Held-out year", "Temporal test"),
        ("S2", "Fold-local trend", "Same year test"),
        ("S3", "Year + district", "Strict task"),
    ]
    for i, (scheme, title, note) in enumerate(labels):
        x = i + 0.08
        box = FancyBboxPatch(
            (x, 0.25), 0.78, 0.5, boxstyle="round,pad=0.03",
            facecolor=COLORS[i], edgecolor="black", linewidth=0.6, alpha=0.9,
        )
        ax.add_patch(box)
        ax.text(x + 0.39, 0.61, scheme, ha="center", va="center", color="white", weight="bold")
        ax.text(x + 0.39, 0.44, title, ha="center", va="center", color="white", fontsize=8)
        ax.text(x + 0.39, 0.13, note, ha="center", va="center", fontsize=8)
        if i < 3:
            ax.annotate("", xy=(x + 1.00, 0.50), xytext=(x + 0.82, 0.50),
                        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.1})
    fig.text(0.01, 0.98, "Figure 1", weight="bold", va="top")
    fig.text(0.01, 0.91, "Nested information sets used in the frozen audit", style="italic", va="top")
    fig.text(0.01, 0.01, "Note. The sequential differences are order-dependent contrasts, not additive components.", fontsize=8)
    save(fig, "figure_01_protocol")


def figure_2_contrasts() -> None:
    contrasts = pd.read_csv(FORMAL / "sequential_contrasts_bootstrap.csv")
    summaries = pd.read_csv(FORMAL / "model_scheme_summaries.csv")
    refs = summaries[["dataset", "model", "seed", "scheme", "mse"]].rename(
        columns={"scheme": "reference_scheme", "mse": "reference_mse"}
    )
    contrasts = contrasts.merge(
        refs, on=["dataset", "model", "seed", "reference_scheme"], how="left", validate="one_to_one"
    )
    contrasts["relative_change"] = 100 * contrasts["point_mse_difference"] / contrasts["reference_mse"]
    order = ["split_contrast", "trend_contrast", "spatial_contrast"]
    titles = ["Split", "Trend", "Spatial"]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 4.2), sharey=True)
    for ax, contrast_name, title in zip(axes, order, titles):
        part = contrasts[contrasts["contrast"] == contrast_name]
        for color, dataset in zip(COLORS, DATASET_ORDER):
            vals = part.loc[part["dataset"] == dataset, "relative_change"].to_numpy()
            jitter = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(vals, jitter, s=12, alpha=0.75, color=color, label=DATASET_LABELS[dataset])
        med = float(part["relative_change"].median())
        ax.axvline(0, color="#555555", lw=0.8, ls="--")
        ax.axvline(med, color="#000000", lw=1.2)
        ax.set_title(title)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.text(0.03, 0.04, f"median {med:.1f}%", transform=ax.transAxes, fontsize=8)
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.27), ncol=2)
    fig.supxlabel("Relative MSE change (%)", y=0.17, fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.34, wspace=0.30)
    fig.text(0.01, 0.98, "Figure 2", weight="bold", va="top")
    fig.text(0.01, 0.90, "Cell-level relative MSE changes for the three sequential contrasts", style="italic", va="top")
    fig.text(0.01, 0.015, "Note. Each point is one dataset-model-seed cell. The full bootstrap intervals are reported in the result ledger.", fontsize=7.5)
    save(fig, "figure_02_contrasts")


def figure_3_s3_skill() -> None:
    summaries = pd.read_csv(FORMAL / "model_scheme_summaries.csv")
    s3 = summaries[(summaries["scheme"] == "S3") & summaries["dataset"].isin(DATASET_ORDER)].copy()
    means = s3.groupby(["dataset", "model"], as_index=False)[["r2", "weather_skill"]].mean()
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.4), sharex=True)
    x = np.arange(len(MODEL_ORDER))
    width = 0.18
    for panel, metric, label in zip(
        axes,
        ["r2", "weather_skill"],
        ["Mean S3 R²", "Mean S3 feature-set skill"],
    ):
        for i, (color, dataset) in enumerate(zip(COLORS, DATASET_ORDER)):
            vals = [
                float(means.loc[(means["dataset"] == dataset) & (means["model"] == model), metric].iloc[0])
                for model in MODEL_ORDER
            ]
            panel.bar(x + (i - 1.5) * width, vals, width=width, color=color, edgecolor="black", linewidth=0.3,
                      label=DATASET_LABELS[dataset])
        panel.set_ylabel(label)
        panel.set_ylim(0, 0.55)
        panel.grid(axis="y", color="#dddddd", linewidth=0.5)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=20, ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.88))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.79, bottom=0.20, hspace=0.22)
    fig.text(0.01, 0.99, "Figure 3", weight="bold", va="top")
    fig.text(0.01, 0.94, "Strict-protocol performance across the frozen model pool", style="italic", va="top")
    fig.text(
        0.01,
        0.015,
        "Note. Bars are means over five protocol-frozen seeds. Feature-set skill is relative to the global outer-training mean available under S3.",
        fontsize=7.5,
    )
    save(fig, "figure_03_s3_skill")


def figure_4_year_strata() -> None:
    strata = pd.read_csv(FORMAL / "year_strata_summaries.csv")
    strata = strata[(strata["scheme"] == "S3") & strata["dataset"].isin(DATASET_ORDER)]
    strata = strata[strata["year_stratum"].isin(["disaster", "ordinary"])]
    means = strata.groupby(["dataset", "year_stratum"], as_index=False)["rmse"].mean()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(DATASET_ORDER))
    width = 0.34
    for offset, stratum, color, label in [
        (-width / 2, "ordinary", "#0077BB", "Ordinary"),
        (width / 2, "disaster", "#CC3311", "Lower tail"),
    ]:
        vals = [float(means.loc[(means["dataset"] == d) & (means["year_stratum"] == stratum), "rmse"].iloc[0]) for d in DATASET_ORDER]
        ax.bar(x + offset, vals, width=width, color=color, edgecolor="black", linewidth=0.4, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_ORDER], rotation=15, ha="right")
    ax.set_ylabel("Mean S3 RMSE (original yield scale)")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.80, bottom=0.27)
    fig.text(0.01, 0.98, "Figure 4", weight="bold", va="top")
    fig.text(0.01, 0.92, "Descriptive S3 error by outcome stratum", style="italic", va="top")
    fig.text(
        0.01,
        0.015,
        "Note. Bars average 25 model-seed cells. Training anomalies set the thresholds; held-out yields assign district-year cells after prediction.",
        fontsize=7.5,
    )
    save(fig, "figure_04_year_strata")


if __name__ == "__main__":
    configure_style()
    figure_1_protocol()
    figure_2_contrasts()
    figure_3_s3_skill()
    figure_4_year_strata()

"""
Bias audit of the COMPAS dataset using IBM's AI Fairness 360 (AIF360).

Requirements:
    pip install aif360 pandas numpy matplotlib scikit-learn

Running:
    python bias_audit.py
The script prints fairness metrics to stdout and stores a visualization
(`fpr_disparity.png`) plus a metrics summary (`fairness_metrics.json`)
in the same directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "compas-analysis-master" / "compas-analysis-master" / "compas-scores.csv"
FIGURE_PATH = ROOT / "fpr_disparity.png"
METRICS_PATH = ROOT / "fairness_metrics.json"

PRIVILEGED_GROUPS = [{"race_binary": 0}]  # 0 -> Caucasian
UNPRIVILEGED_GROUPS = [{"race_binary": 1}]  # 1 -> African-American


def load_and_prepare_dataframe() -> pd.DataFrame:
    """Load COMPAS data and apply standard ProPublica cleaning rules."""
    df = pd.read_csv(DATA_PATH)

    # Align with ProPublica preprocessing (see https://github.com/propublica/compas-analysis)
    df = df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["days_b_screening_arrest"] >= -30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
    ].copy()

    # Keep only Caucasian and African-American subjects for binary protected attribute
    df = df[df["race"].isin(["Caucasian", "African-American"])].copy()

    df["race_binary"] = np.where(df["race"] == "African-American", 1, 0)
    df["score_binary"] = (df["decile_score"] >= 5).astype(int)
    df["two_year_recid"] = df["two_year_recid"].astype(int)

    cols_to_keep = [
        "sex",
        "age",
        "race_binary",
        "two_year_recid",
        "score_binary",
    ]
    return df[cols_to_keep]


def build_datasets(df: pd.DataFrame) -> tuple[BinaryLabelDataset, BinaryLabelDataset]:
    """Create AIF360 BinaryLabelDataset objects for ground truth and predictions."""
    dataset = BinaryLabelDataset(
        favorable_label=0,
        unfavorable_label=1,
        df=df,
        label_names=["two_year_recid"],
        protected_attribute_names=["race_binary"],
        features_names=["sex", "age", "race_binary"],
    )

    prediction_dataset = dataset.copy()
    prediction_dataset.labels = df[["score_binary"]].values

    return dataset, prediction_dataset


def summarize_metrics(dataset: BinaryLabelDataset, predictions: BinaryLabelDataset) -> dict:
    """Compute fairness metrics comparing privileged vs. unprivileged groups."""
    metric = ClassificationMetric(
        dataset,
        predictions,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )

    return {
        "mean_difference": metric.mean_difference(),
        "statistical_parity_difference": metric.statistical_parity_difference(),
        "disparate_impact": metric.disparate_impact(),
        "equal_opportunity_difference": metric.equal_opportunity_difference(),
        "average_odds_difference": metric.average_odds_difference(),
        "false_positive_rate_difference": metric.false_positive_rate_difference(),
        "false_negative_rate_difference": metric.false_negative_rate_difference(),
    }


def plot_false_positive_rates(df: pd.DataFrame) -> None:
    """Visualize false positive rate disparity by race."""
    fpr_by_group = (
        df.groupby("race_binary")
        .apply(
            lambda g: (
                ((g["score_binary"] == 1) & (g["two_year_recid"] == 0)).sum()
                / max((g["two_year_recid"] == 0).sum(), 1)
            )
        )
        .rename({0: "Caucasian", 1: "African-American"})
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4))
    fpr_by_group.plot(kind="bar", ax=ax, color=["#4c72b0", "#dd8452"])
    ax.set_ylabel("False Positive Rate")
    ax.set_title("False Positive Rate by Race (COMPAS)")
    ax.set_ylim(0, min(1, fpr_by_group.max() * 1.2))
    for i, value in enumerate(fpr_by_group.values):
        ax.text(i, value + 0.01, f"{value:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=300)
    plt.close(fig)


def main() -> None:
    df = load_and_prepare_dataframe()
    dataset, prediction_dataset = build_datasets(df)
    metrics = summarize_metrics(dataset, prediction_dataset)

    print("=== Fairness Metrics (African-American vs. Caucasian) ===")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    with METRICS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    plot_false_positive_rates(df)
    print(f"\nSaved metric summary to {METRICS_PATH}")
    print(f"Saved false positive rate plot to {FIGURE_PATH}")


if __name__ == "__main__":
    main()



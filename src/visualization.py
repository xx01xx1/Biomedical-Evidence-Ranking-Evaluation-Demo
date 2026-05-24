"""Visualization helpers for Streamlit and matplotlib."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics_df: pd.DataFrame):
    """Create a grouped bar chart comparing ranking methods across metrics."""
    chart_df = metrics_df.set_index("method")
    figure, axis = plt.subplots(figsize=(9, 4.8))
    chart_df.plot(kind="bar", ax=axis)
    axis.set_title("Ranking Method Comparison")
    axis.set_xlabel("Ranking Method")
    axis.set_ylabel("Metric Value")
    axis.set_ylim(0, max(1.0, chart_df.max().max() * 1.15))
    axis.legend(loc="best")
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    figure.tight_layout()
    return figure


def plot_score_breakdown(results_df: pd.DataFrame, top_n: int = 10):
    """Create a stacked score breakdown chart for top-ranked evidence."""
    top_df = results_df.head(top_n).copy()
    labels = top_df["rank"].astype(str) + ". " + top_df["evidence_id"]

    figure, axis = plt.subplots(figsize=(9, 4.8))
    axis.bar(labels, top_df["keyword_score"], label="Keyword score")
    axis.bar(
        labels,
        top_df["biomedical_term_score"],
        bottom=top_df["keyword_score"],
        label="Biomedical term score",
    )
    axis.set_title(f"Score Breakdown for Top {top_n} Evidence Items")
    axis.set_xlabel("Ranked Evidence")
    axis.set_ylabel("Component Score")
    axis.tick_params(axis="x", rotation=45)
    axis.legend(loc="best")
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    figure.tight_layout()
    return figure

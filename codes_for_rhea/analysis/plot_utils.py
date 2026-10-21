"""Plotting utilities for the RHEA analysis pipeline.

All figures are saved as both PNG and PDF at DPI=300 using a unified
seaborn/matplotlib style.
"""

import logging
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

import config

logger = logging.getLogger(__name__)

# Global style
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": config.DPI,
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "legend.fontsize": 10,
})


def _save_both(fig: plt.Figure, output_path: str) -> None:
    """Save figure to both PNG and PDF."""
    base, _ = os.path.splitext(output_path)
    for fmt in config.FIGURE_FORMATS:
        out = f"{base}.{fmt}"
        fig.savefig(out, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_correlation_heatmap(corr_df: pd.DataFrame, output_path: str) -> None:
    """Plot a heatmap of correlation coefficients with annotations.

    Parameters
    ----------
    corr_df : pd.DataFrame
        Long-form DataFrame with columns:
        [feature, target, method, correlation, ci_lower, ci_upper].
    output_path : str
        Base path (without extension) for the output figure.
    """
    pivot = corr_df.pivot_table(
        index="feature", columns=["target", "method"], values="correlation"
    )
    fig, ax = plt.subplots(figsize=(max(6, pivot.shape[1] * 1.2), max(6, pivot.shape[0] * 0.5)))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix")
    _save_both(fig, output_path)
    logger.info(f"Saved correlation heatmap to {output_path}.")


def plot_scatter_with_regression(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    output_path: str,
    title: str = None,
) -> None:
    """Scatter plot with regression line and annotated r/p values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the data.
    x_col, y_col : str
        Column names for x and y axes.
    output_path : str
        Output path (no extension).
    title : str, optional
        Plot title.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.regplot(data=df, x=x_col, y=y_col, scatter_kws={"s": 8, "alpha": 0.4}, line_kws={"color": "red"}, ax=ax)

    # Compute Pearson r and p
    r, p = stats.pearsonr(df[x_col], df[y_col])
    ax.annotate(
        f"r={r:.3f}, p={p:.2e}",
        xy=(0.05, 0.95),
        xycoords="axes fraction",
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    if title:
        ax.set_title(title)
    _save_both(fig, output_path)
    logger.info(f"Saved scatter plot to {output_path}.")


def plot_correlation_scatter_grid(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    output_dir: str,
    prefix: str,
) -> List[Tuple[str, str]]:
    """Batch-generate scatter plots for each feature vs a target.

    Returns
    -------
    List[Tuple[str, str]]
        List of (figure_path, description) for the figure list.
    """
    records = []
    for feat in feature_cols:
        if feat not in df.columns:
            logger.warning(f"Column {feat} not found; skipping scatter plot.")
            continue
        fname = f"{prefix}_{feat}_vs_{target_col}"
        out_path = os.path.join(output_dir, fname)
        plot_scatter_with_regression(
            df, feat, target_col, out_path, title=f"{feat} vs {target_col}"
        )
        records.append((fname, f"Scatter plot of {feat} vs {target_col}"))
    return records


def plot_sensitivity_scatter(
    delta_x: np.ndarray,
    delta_y: np.ndarray,
    title: str,
    output_path: str,
) -> None:
    """Scatter plot for sensitivity analysis (e.g. delta_C vs delta_H)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(delta_x, delta_y, s=5, alpha=0.3)
    ax.set_xlabel("Distance")
    ax.set_ylabel("|ΔH|")
    ax.set_title(title)

    # Annotate Spearman r
    r, p = stats.spearmanr(delta_x, delta_y)
    ax.annotate(
        f"ρ={r:.3f}, p={p:.2e}",
        xy=(0.05, 0.95),
        xycoords="axes fraction",
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    _save_both(fig, output_path)
    logger.info(f"Saved sensitivity scatter to {output_path}.")


def plot_sensitivity_box_binned(
    delta_x: np.ndarray,
    delta_y: np.ndarray,
    bins: int,
    title: str,
    output_path: str,
) -> None:
    """Binned box plot of delta_y against quantile bins of delta_x."""
    fig, ax = plt.subplots(figsize=(6, 5))
    df_tmp = pd.DataFrame({"x": delta_x, "y": delta_y})
    df_tmp["bin"] = pd.qcut(df_tmp["x"], q=bins, duplicates="drop")
    sns.boxplot(data=df_tmp, x="bin", y="y", ax=ax, color="lightgray", fliersize=0)
    # Overlay individual data points
    sns.stripplot(data=df_tmp, x="bin", y="y", ax=ax, color="black", alpha=0.3, size=3, jitter=True)
    # Overlay mean points
    sns.pointplot(
        data=df_tmp, x="bin", y="y", ax=ax,
        color="red", markers="D", linestyles="", scale=0.8,
        estimator="mean", errwidth=0,
    )
    ax.set_xlabel("Distance bins (quantile)")
    ax.set_ylabel("|ΔH|")
    ax.set_title(title)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    _save_both(fig, output_path)
    logger.info(f"Saved binned box plot to {output_path}.")


def plot_sensitivity_vs_threshold(
    thresholds: List,
    sensitivities: List,
    title: str,
    output_path: str,
) -> None:
    """Line plot of sensitivity vs threshold."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(thresholds, sensitivities, marker="o", linestyle="-")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Sensitivity (Spearman ρ)")
    ax.set_title(title)
    ax.grid(True)
    _save_both(fig, output_path)
    logger.info(f"Saved sensitivity-vs-threshold plot to {output_path}.")


def plot_permutation_test(
    real_value: float,
    random_distribution: np.ndarray,
    title: str,
    output_path: str,
) -> None:
    """Histogram of permutation distribution with real value and P95 marked."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hist(random_distribution, bins=50, color="gray", alpha=0.7, edgecolor="black")
    ax.axvline(real_value, color="red", linestyle="--", linewidth=2, label=f"Real = {real_value:.3f}")
    p95 = np.percentile(random_distribution, 95)
    ax.axvline(p95, color="blue", linestyle=":", linewidth=2, label=f"P95 = {p95:.3f}")
    ax.set_xlabel("Correlation under permutation")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend()
    _save_both(fig, output_path)
    logger.info(f"Saved permutation test plot to {output_path}.")


def plot_repeatability_heatmap(
    matrix: np.ndarray,
    x_labels: List[str],
    y_labels: List[str],
    title: str,
    output_path: str,
    vmin: float = 0,
    vmax: float = 1,
) -> None:
    """Heatmap for repeatability metrics (e.g. Q_H across theta/epsilon grid)."""
    fig, ax = plt.subplots(figsize=(max(6, len(x_labels) * 1.2), max(5, len(y_labels) * 0.6)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=vmin,
        vmax=vmax,
        xticklabels=x_labels,
        yticklabels=y_labels,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(title)
    _save_both(fig, output_path)
    logger.info(f"Saved repeatability heatmap to {output_path}.")


def plot_similar_vs_random_box(
    similar_vals: np.ndarray,
    random_vals: np.ndarray,
    title: str,
    output_path: str,
) -> None:
    """Box plot comparing similar-pair vs random-pair distributions."""
    fig, ax = plt.subplots(figsize=(6, 5))
    data_dict = {"Similar": similar_vals, "Random": random_vals}
    df_box = pd.DataFrame({k: pd.Series(v) for k, v in data_dict.items()})
    df_box_melted = df_box.melt(var_name="Group", value_name="|ΔH|")
    sns.boxplot(data=df_box_melted, x="Group", y="|ΔH|", ax=ax, palette="Set2")
    sns.stripplot(data=df_box_melted, x="Group", y="|ΔH|", ax=ax, color="black", alpha=0.4, size=4, jitter=True)
    ax.set_title(title)
    _save_both(fig, output_path)
    logger.info(f"Saved similar-vs-random box plot to {output_path}.")


def plot_repeatability_metrics_vs_threshold(
    thresholds: List,
    metrics: dict,
    title: str,
    output_path: str,
    xlabel: str = "Threshold",
) -> None:
    """Line plot of multiple repeatability metrics vs a threshold.

    Parameters
    ----------
    thresholds : List
        X-axis values (e.g., quantiles or theta values).
    metrics : dict
        Mapping from metric name to list of values.
    title : str
        Plot title.
    output_path : str
        Base path (without extension) for the output figure.
    xlabel : str, optional
        X-axis label.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, values in metrics.items():
        ax.plot(thresholds, values, marker="o", linestyle="-", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Metric value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    _save_both(fig, output_path)
    logger.info(f"Saved repeatability-metrics plot to {output_path}.")


def save_figure_list(
    figure_records: List[Tuple[str, str]], output_path: str
) -> None:
    """Save a CSV inventory of generated figures.

    Parameters
    ----------
    figure_records : List[Tuple[str, str]]
        Each tuple is (figure_name, description).
    output_path : str
        Path to the output CSV file.
    """
    df = pd.DataFrame(figure_records, columns=["figure_name", "description"])
    df.to_csv(output_path, index=False)
    logger.info(f"Saved figure list to {output_path}.")

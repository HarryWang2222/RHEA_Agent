"""Step 1: Global correlation analysis.

Computes Pearson and Spearman correlations between features (raw elements,
clr elements, orientation quaternions, mis2mean) and target properties (H, M),
with bootstrap confidence intervals.
"""

import logging
import os
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config
import plot_utils

logger = logging.getLogger(__name__)


def _interpret_correlation(r: float, ci_lower: float, ci_upper: float) -> str:
    """Generate interpretation string for a single correlation."""
    abs_r = abs(r)
    parts = []
    if abs_r < 0.1:
        parts.append("几乎无相关")
    elif abs_r < 0.3:
        parts.append("弱相关")
    elif abs_r < 0.5:
        parts.append("中等相关")
    else:
        parts.append("较强相关")

    if ci_lower < 0 < ci_upper:
        parts.append("不稳定相关")
    return ", ".join(parts)


def bootstrap_correlation(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "pearson",
    n_boot: int = None,
    random_state: int = None,
) -> Tuple[float, float, float]:
    """Compute correlation and its bootstrap 95% CI.

    Returns
    -------
    Tuple[float, float, float]
        (correlation, ci_lower, ci_upper)
    """
    if n_boot is None:
        n_boot = config.BOOTSTRAP_N
    if random_state is None:
        random_state = config.RANDOM_SEED

    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)

    def _corr(a, b):
        if method == "pearson":
            return stats.pearsonr(a, b)[0]
        return stats.spearmanr(a, b)[0]

    real = _corr(x, y)
    rng = np.random.default_rng(random_state)
    boot_vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_vals.append(_corr(x[idx], y[idx]))
    boot_vals = np.array(boot_vals)
    ci_lower, ci_upper = np.percentile(boot_vals, [2.5, 97.5])
    return real, float(ci_lower), float(ci_upper)


def compute_correlation_matrix(
    df: pd.DataFrame,
    features: list,
    targets: list,
    methods: list = None,
) -> pd.DataFrame:
    """Compute correlation matrix with bootstrap CIs.

    Returns
    -------
    pd.DataFrame
        Long-form results with columns:
        feature, target, method, correlation, ci_lower, ci_upper, interpretation.
    """
    if methods is None:
        methods = ["pearson", "spearman"]
    records = []
    for feat in features:
        if feat not in df.columns:
            logger.warning(f"Feature {feat} not found; skipping.")
            continue
        for tgt in targets:
            if tgt not in df.columns:
                logger.warning(f"Target {tgt} not found; skipping.")
                continue
            for method in methods:
                r, ci_l, ci_u = bootstrap_correlation(
                    df[feat].values, df[tgt].values, method=method
                )
                interp = _interpret_correlation(r, ci_l, ci_u)
                records.append({
                    "feature": feat,
                    "target": tgt,
                    "method": method,
                    "correlation": r,
                    "ci_lower": ci_l,
                    "ci_upper": ci_u,
                    "interpretation": interp,
                })
    return pd.DataFrame(records)


def run_global_correlation(df: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Execute Step 1 global correlation analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame (must contain raw, clr, orientation columns).
    cfg : module, optional
        Configuration module. Defaults to config.

    Returns
    -------
    pd.DataFrame
        Correlation results DataFrame.
    """
    if cfg is None:
        cfg = config

    logger.info("Step 1: Global correlation analysis started.")

    # 1. Raw elements vs properties
    raw_results = compute_correlation_matrix(
        df, cfg.ELEMENT_COLS, cfg.PROPERTY_COLS
    )

    # 2. clr elements vs properties
    clr_available = [c for c in cfg.CLR_COLS if c in df.columns]
    if not clr_available:
        logger.warning("No clr columns found; skipping clr correlation.")
        clr_results = pd.DataFrame()
    else:
        clr_results = compute_correlation_matrix(
            df, clr_available, cfg.PROPERTY_COLS
        )

    # 3. Orientation variables vs properties
    ori_cols = cfg.ORIENTATION_COLS + ["ebsd_mis2mean"]
    ori_available = [c for c in ori_cols if c in df.columns]
    ori_results = compute_correlation_matrix(
        df, ori_available, cfg.PROPERTY_COLS
    )

    all_results = pd.concat([raw_results, clr_results, ori_results], ignore_index=True)

    # Extra annotations
    all_results["extra_note"] = ""
    # Pearson vs Spearman direction consistency
    for (feat, tgt), sub in all_results.groupby(["feature", "target"]):
        pearson_r = sub.loc[sub["method"] == "pearson", "correlation"]
        spearman_r = sub.loc[sub["method"] == "spearman", "correlation"]
        if len(pearson_r) and len(spearman_r):
            if np.sign(pearson_r.values[0]) == np.sign(spearman_r.values[0]):
                mask = (all_results["feature"] == feat) & (all_results["target"] == tgt)
                all_results.loc[mask, "extra_note"] += "趋势方向一致; "

    # Raw vs clr divergence warning
    for tgt in cfg.PROPERTY_COLS:
        for raw_col in cfg.ELEMENT_COLS:
            clr_col = f"clr_{raw_col.lower()}"
            if clr_col not in all_results["feature"].values:
                continue
            r_raw = all_results.loc[
                (all_results["feature"] == raw_col) & (all_results["target"] == tgt) & (all_results["method"] == "spearman"),
                "correlation",
            ]
            r_clr = all_results.loc[
                (all_results["feature"] == clr_col) & (all_results["target"] == tgt) & (all_results["method"] == "spearman"),
                "correlation",
            ]
            if len(r_raw) and len(r_clr):
                if abs(r_raw.values[0] - r_clr.values[0]) > 0.15:
                    mask = (all_results["feature"] == raw_col) & (all_results["target"] == tgt)
                    all_results.loc[mask, "extra_note"] += "可能存在成分闭合效应; "

    all_results["extra_note"] = all_results["extra_note"].str.rstrip("; ")

    # Save table
    out_csv = os.path.join(cfg.TABLES_DIR, "correlation_results.csv")
    all_results.to_csv(out_csv, index=False)
    logger.info(f"Saved correlation results to {out_csv}.")

    # Plots
    plot_utils.plot_correlation_heatmap(
        all_results,
        os.path.join(cfg.FIGURES_DIR, "fig_correlation_heatmap"),
    )

    figure_records = []
    for tgt in cfg.PROPERTY_COLS:
        recs = plot_utils.plot_correlation_scatter_grid(
            df, cfg.ELEMENT_COLS, tgt, cfg.FIGURES_DIR, prefix=f"fig_element_vs_property"
        )
        figure_records.extend(recs)
        if clr_available:
            recs = plot_utils.plot_correlation_scatter_grid(
                df, clr_available, tgt, cfg.FIGURES_DIR, prefix="fig_clr_vs_property"
            )
            figure_records.extend(recs)

    # Save figure list CSV (append later in main)
    plot_utils.save_figure_list(
        figure_records, os.path.join(cfg.TABLES_DIR, "figure_list_step1.csv")
    )

    logger.info("Step 1: Global correlation analysis completed.")
    return all_results

"""Step 2 and Step 3: Conditioned sensitivity analyses.

Step 2 evaluates how composition differences affect property variation
when orientation is held nearly constant (delta_g < theta).

Step 3 evaluates how orientation differences affect property variation
when composition is held nearly constant (delta_C_clr < epsilon).
"""

import logging
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config
import orientation_utils
import plot_utils

logger = logging.getLogger(__name__)


def _interpret_sensitivity(
    s: float, n_pairs: int, is_significant: bool, min_pairs: int
) -> str:
    """Generate interpretation string for a sensitivity metric."""
    abs_s = abs(s)
    if abs_s < 0.1:
        strength = "很弱"
    elif abs_s < 0.3:
        strength = "弱"
    elif abs_s < 0.5:
        strength = "较明显"
    else:
        strength = "强烈"
    parts = [f"{strength}相关"]
    if is_significant:
        parts.append("显著高于随机基线")
    if n_pairs < min_pairs:
        parts.append("统计不稳定")
    return "，".join(parts)


def _compute_pairwise_distances(
    arr: np.ndarray,
    metric: str = "euclidean",
    max_pairs: int = 500000,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise distances for an array of vectors.

    If the total number of pairs exceeds ``max_pairs``, a random subset
    is drawn. The sampling logic mirrors
    :func:`orientation_utils.compute_pairwise_orientation_distance`
    to ensure index alignment when the same parameters are used.
    """
    arr = np.asarray(arr, dtype=float)
    n = arr.shape[0]
    total_pairs = n * (n - 1) // 2
    rng = np.random.default_rng(random_state)

    if total_pairs > max_pairs:
        logger.info(
            "Pair count %d exceeds max_pairs %d; randomly sampling %d pairs.",
            total_pairs, max_pairs, max_pairs,
        )
        idx_i = rng.integers(0, n, size=max_pairs)
        idx_j = rng.integers(0, n, size=max_pairs)
        mask = idx_i != idx_j
        attempts = 0
        while not mask.all() and attempts < 10:
            idx_j[~mask] = rng.integers(0, n, size=(~mask).sum())
            mask = idx_i != idx_j
            attempts += 1
        if not mask.all():
            idx_j[~mask] = (idx_j[~mask] + 1) % n
        pairs = np.stack([idx_i, idx_j], axis=1)
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        if len(pairs) > max_pairs:
            choice = rng.choice(len(pairs), size=max_pairs, replace=False)
            pairs = pairs[choice]
        idx_i = pairs[:, 0]
        idx_j = pairs[:, 1]
        if metric == "euclidean":
            distances = np.linalg.norm(arr[idx_i] - arr[idx_j], axis=1)
        else:
            from scipy.spatial.distance import cdist
            distances = cdist(arr[idx_i], arr[idx_j], metric=metric).diagonal()
    else:
        idx_i, idx_j = np.triu_indices(n, k=1)
        if metric == "euclidean":
            distances = np.linalg.norm(arr[idx_i] - arr[idx_j], axis=1)
        else:
            from scipy.spatial.distance import pdist
            distances = pdist(arr, metric=metric)

    logger.info(
        "Computed %d pairwise distances (metric=%s, mean=%.4f).",
        len(distances), metric, float(distances.mean()),
    )
    return idx_i, idx_j, distances


def compute_composition_sensitivity(
    df: pd.DataFrame, cfg=None
) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    """Step 2: Composition sensitivity under fixed orientation.

    Returns
    -------
    Tuple[pd.DataFrame, List[Tuple[str, str]]]
        Results DataFrame and figure records.
    """
    if cfg is None:
        cfg = config

    logger.info("Step 2: Composition sensitivity under fixed orientation started.")

    orientations = df[cfg.ORIENTATION_COLS].to_numpy(dtype=float)
    comp_raw = df[cfg.ELEMENT_COLS].to_numpy(dtype=float)
    comp_clr = df[cfg.CLR_COLS].to_numpy(dtype=float)

    logger.info("Computing pairwise orientation distances...")
    idx_i_ori, idx_j_ori, delta_g = (
        orientation_utils.compute_pairwise_orientation_distance(
            orientations, max_pairs=cfg.MAX_PAIRS, random_state=cfg.RANDOM_SEED
        )
    )

    logger.info("Computing pairwise composition distances...")
    idx_i_comp, idx_j_comp, delta_C_raw = _compute_pairwise_distances(
        comp_raw, metric="euclidean", max_pairs=cfg.MAX_PAIRS,
        random_state=cfg.RANDOM_SEED,
    )
    _, _, delta_C_clr = _compute_pairwise_distances(
        comp_clr, metric="euclidean", max_pairs=cfg.MAX_PAIRS,
        random_state=cfg.RANDOM_SEED,
    )

    if not (
        np.array_equal(idx_i_ori, idx_i_comp) and np.array_equal(idx_j_ori, idx_j_comp)
    ):
        logger.warning(
            "Pair indices misaligned; recomputing composition distances using orientation pairs."
        )
        idx_i, idx_j = idx_i_ori, idx_j_ori
        delta_C_raw = np.linalg.norm(comp_raw[idx_i] - comp_raw[idx_j], axis=1)
        delta_C_clr = np.linalg.norm(comp_clr[idx_i] - comp_clr[idx_j], axis=1)
    else:
        idx_i, idx_j = idx_i_ori, idx_j_ori

    records = []
    figure_records: List[Tuple[str, str]] = []

    for prop in cfg.PROPERTY_COLS:
        if prop not in df.columns:
            logger.warning("Property %s not found; skipping.", prop)
            continue

        H = df[prop].to_numpy(dtype=float)
        std_H = float(np.std(H))
        delta_H_all = np.abs(H[idx_i] - H[idx_j])

        for theta in cfg.THETA_LIST:
            mask = delta_g < theta
            n_pairs = int(mask.sum())

            if n_pairs < 2:
                logger.warning("theta=%d deg, prop=%s: only %d pairs; skipping.", theta, prop, n_pairs)
                continue

            delta_C_clr_sub = delta_C_clr[mask]
            delta_H_sub = delta_H_all[mask]

            S_C_pearson = float(stats.pearsonr(delta_C_clr_sub, delta_H_sub)[0])
            S_C_spearman = float(stats.spearmanr(delta_C_clr_sub, delta_H_sub)[0])

            slope, _, _, _, _ = stats.linregress(delta_C_clr_sub, delta_H_sub)
            beta_C_raw = float(slope)
            beta_C = (beta_C_raw / std_H) / 1.0 if std_H > 0 else np.nan

            rng = np.random.default_rng(cfg.RANDOM_SEED)
            perm_vals = np.empty(cfg.PERMUTATION_N)
            for p_idx in range(cfg.PERMUTATION_N):
                shuffled = rng.permutation(delta_C_clr_sub)
                perm_vals[p_idx] = stats.spearmanr(shuffled, delta_H_sub)[0]
            p95_random = float(np.percentile(perm_vals, 95))
            is_significant = bool(S_C_spearman > p95_random)

            interpretation = _interpret_sensitivity(
                S_C_spearman, n_pairs, is_significant, cfg.MIN_PAIRS_FOR_STATS
            )

            records.append({
                "property": prop,
                "theta": theta,
                "n_pairs": n_pairs,
                "n_pairs_stable": n_pairs,
                "S_C_pearson": S_C_pearson,
                "S_C_spearman": S_C_spearman,
                "beta_C": beta_C,
                "p95_random": p95_random,
                "is_significant": is_significant,
                "interpretation": interpretation,
            })

            if n_pairs >= 10:
                fig_name = f"fig_fixed_orientation_deltaC_deltaH_scatter_theta{theta}_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_sensitivity_scatter(
                    delta_C_clr_sub, delta_H_sub,
                    title=f"Fixed Orientation (theta<{theta} deg) | dC_clr vs d{prop}",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Scatter dC_clr vs d{prop} for theta<{theta} deg"))

                fig_name = f"fig_fixed_orientation_deltaC_bins_deltaH_box_theta{theta}_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_sensitivity_box_binned(
                    delta_C_clr_sub, delta_H_sub, bins=5,
                    title=f"Fixed Orientation (theta<{theta} deg) | d{prop} vs dC_clr bins",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Binned box plot for theta<{theta} deg ({prop})"))

                fig_name = f"fig_permutation_SC_theta{theta}_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_permutation_test(
                    S_C_spearman, perm_vals,
                    title=f"Permutation Test S_C | theta={theta} deg, {prop}",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Permutation test S_C at theta={theta} deg ({prop})"))

    results_df = pd.DataFrame(records)
    if not results_df.empty:
        for prop in cfg.PROPERTY_COLS:
            sub = results_df[results_df["property"] == prop]
            if len(sub) > 1:
                fig_name = f"fig_composition_sensitivity_vs_theta_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_sensitivity_vs_threshold(
                    sub["theta"].tolist(),
                    sub["S_C_spearman"].tolist(),
                    title=f"Composition Sensitivity vs Orientation Threshold ({prop})",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Composition sensitivity vs theta for {prop}"))

        out_csv = os.path.join(cfg.TABLES_DIR, "composition_sensitivity_under_fixed_orientation.csv")
        results_df.to_csv(out_csv, index=False)
        logger.info("Saved composition sensitivity results to %s.", out_csv)

    logger.info("Step 2: Composition sensitivity analysis completed.")
    return results_df, figure_records


def compute_orientation_sensitivity(
    df: pd.DataFrame, cfg=None
) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    """Step 3: Orientation sensitivity under fixed composition.

    Returns
    -------
    Tuple[pd.DataFrame, List[Tuple[str, str]]]
        Results DataFrame and figure records.
    """
    if cfg is None:
        cfg = config

    logger.info("Step 3: Orientation sensitivity under fixed composition started.")

    orientations = df[cfg.ORIENTATION_COLS].to_numpy(dtype=float)
    comp_clr = df[cfg.CLR_COLS].to_numpy(dtype=float)

    logger.info("Computing pairwise orientation distances...")
    idx_i_ori, idx_j_ori, delta_g = (
        orientation_utils.compute_pairwise_orientation_distance(
            orientations, max_pairs=cfg.MAX_PAIRS, random_state=cfg.RANDOM_SEED
        )
    )

    logger.info("Computing pairwise clr composition distances...")
    idx_i_comp, idx_j_comp, delta_C_clr = _compute_pairwise_distances(
        comp_clr, metric="euclidean", max_pairs=cfg.MAX_PAIRS,
        random_state=cfg.RANDOM_SEED,
    )

    if not (
        np.array_equal(idx_i_ori, idx_i_comp) and np.array_equal(idx_j_ori, idx_j_comp)
    ):
        logger.warning(
            "Pair indices misaligned in Step 3; recomputing orientation distances for shared pairs."
        )
        idx_i, idx_j = idx_i_comp, idx_j_comp
        rot = orientation_utils.quaternion_to_rotation_obj(orientations)
        rot_inv = rot.inv()
        r_rel = rot_inv[idx_i] * rot[idx_j]
        delta_g = np.degrees(r_rel.magnitude())
    else:
        idx_i, idx_j = idx_i_ori, idx_j_ori

    records = []
    figure_records: List[Tuple[str, str]] = []

    for prop in cfg.PROPERTY_COLS:
        if prop not in df.columns:
            logger.warning("Property %s not found; skipping.", prop)
            continue

        H = df[prop].to_numpy(dtype=float)
        std_H = float(np.std(H))
        delta_H_all = np.abs(H[idx_i] - H[idx_j])

        for q in cfg.COMPOSITION_QUANTILES:
            epsilon = float(np.quantile(delta_C_clr, q))
            mask = delta_C_clr < epsilon
            n_pairs = int(mask.sum())

            if n_pairs < 2:
                logger.warning("q=%.0f%%, prop=%s: only %d pairs; skipping.", q * 100, prop, n_pairs)
                continue

            delta_g_sub = delta_g[mask]
            delta_H_sub = delta_H_all[mask]

            S_g_pearson = float(stats.pearsonr(delta_g_sub, delta_H_sub)[0])
            S_g_spearman = float(stats.spearmanr(delta_g_sub, delta_H_sub)[0])

            slope, _, _, _, _ = stats.linregress(delta_g_sub, delta_H_sub)
            beta_g_raw = float(slope)
            beta_g = (beta_g_raw / std_H) / 1.0 if std_H > 0 else np.nan

            rng = np.random.default_rng(cfg.RANDOM_SEED)
            perm_vals = np.empty(cfg.PERMUTATION_N)
            for p_idx in range(cfg.PERMUTATION_N):
                shuffled = rng.permutation(delta_g_sub)
                perm_vals[p_idx] = stats.spearmanr(shuffled, delta_H_sub)[0]
            p95_random = float(np.percentile(perm_vals, 95))
            is_significant = bool(S_g_spearman > p95_random)

            interpretation = _interpret_sensitivity(
                S_g_spearman, n_pairs, is_significant, cfg.MIN_PAIRS_FOR_STATS
            )

            records.append({
                "property": prop,
                "quantile": q,
                "epsilon": epsilon,
                "n_pairs": n_pairs,
                "S_g_pearson": S_g_pearson,
                "S_g_spearman": S_g_spearman,
                "beta_g": beta_g,
                "p95_random": p95_random,
                "is_significant": is_significant,
                "interpretation": interpretation,
            })

            if n_pairs >= 10:
                fig_name = f"fig_fixed_composition_deltag_deltaH_scatter_q{int(q*100)}_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_sensitivity_scatter(
                    delta_g_sub, delta_H_sub,
                    title=f"Fixed Composition (q<{q:.0%}) | dg vs d{prop}",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Scatter dg vs d{prop} for q<{q:.0%}"))

                fig_name = f"fig_fixed_composition_deltag_bins_deltaH_box_q{int(q*100)}_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_sensitivity_box_binned(
                    delta_g_sub, delta_H_sub, bins=5,
                    title=f"Fixed Composition (q<{q:.0%}) | d{prop} vs dg bins",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Binned box plot for q<{q:.0%} ({prop})"))

                fig_name = f"fig_permutation_Sg_q{int(q*100)}_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_permutation_test(
                    S_g_spearman, perm_vals,
                    title=f"Permutation Test S_g | q={q:.0%}, {prop}",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Permutation test S_g at q={q:.0%} ({prop})"))

    results_df = pd.DataFrame(records)
    if not results_df.empty:
        for prop in cfg.PROPERTY_COLS:
            sub = results_df[results_df["property"] == prop]
            if len(sub) > 1:
                fig_name = f"fig_orientation_sensitivity_vs_quantile_{prop}"
                out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                plot_utils.plot_sensitivity_vs_threshold(
                    sub["quantile"].tolist(),
                    sub["S_g_spearman"].tolist(),
                    title=f"Orientation Sensitivity vs Composition Quantile ({prop})",
                    output_path=out_path,
                )
                figure_records.append((fig_name, f"Orientation sensitivity vs quantile for {prop}"))

        out_csv = os.path.join(cfg.TABLES_DIR, "orientation_sensitivity_under_fixed_composition.csv")
        results_df.to_csv(out_csv, index=False)
        logger.info("Saved orientation sensitivity results to %s.", out_csv)

    logger.info("Step 3: Orientation sensitivity analysis completed.")
    return results_df, figure_records

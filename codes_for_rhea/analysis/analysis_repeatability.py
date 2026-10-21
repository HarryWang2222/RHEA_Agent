"""Step 4: Repeatability and descriptive adequacy analysis.

Evaluates whether similar orientation + similar composition leads to
similar properties, quantified by Q_H, R_H, and eta_H.
"""

import logging
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import orientation_utils
import plot_utils
from analysis_conditioned_sensitivity import _compute_pairwise_distances

logger = logging.getLogger(__name__)


def _interpret_repeatability(Q_H: float, R_H: float, eta_H: float) -> str:
    """Generate interpretation for repeatability metrics."""
    parts = []

    if Q_H < 0.1:
        parts.append("Q_H: 几乎不能降低")
    elif Q_H < 0.3:
        parts.append("Q_H: 弱降低")
    elif Q_H < 0.5:
        parts.append("Q_H: 较明显降低")
    else:
        parts.append("Q_H: 明显降低")

    if R_H > 0.9:
        parts.append("R_H: 几乎无提升")
    elif R_H > 0.7:
        parts.append("R_H: 较弱提升")
    elif R_H > 0.5:
        parts.append("R_H: 有一定提升")
    elif R_H > 0.3:
        parts.append("R_H: 较好提升")
    else:
        parts.append("R_H: 很强提升")

    if eta_H < 0.1:
        parts.append("eta_H: 很弱充分性")
    elif eta_H < 0.3:
        parts.append("eta_H: 少量充分性")
    elif eta_H < 0.5:
        parts.append("eta_H: 中等充分性")
    elif eta_H < 0.7:
        parts.append("eta_H: 较强充分性")
    else:
        parts.append("eta_H: 高度充分")

    return "; ".join(parts)


def compute_repeatability_metrics(
    df: pd.DataFrame, cfg=None
) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    """Step 4: Compute repeatability metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame.
    cfg : module, optional
        Configuration module. Defaults to :mod:`config`.

    Returns
    -------
    Tuple[pd.DataFrame, List[Tuple[str, str]]]
        Results DataFrame and figure records.
    """
    if cfg is None:
        cfg = config

    logger.info("Step 4: Repeatability analysis started.")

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
            "Pair indices misaligned in repeatability analysis; recomputing orientation distances."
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
        std_H_all = float(np.std(H))
        var_H_all = float(np.var(H))
        delta_H_all = np.abs(H[idx_i] - H[idx_j])

        for theta in cfg.THETA_LIST:
            for q in cfg.COMPOSITION_QUANTILES:
                epsilon = float(np.quantile(delta_C_clr, q))
                mask = (delta_g < theta) & (delta_C_clr < epsilon)
                n_pairs = int(mask.sum())

                if n_pairs < 2:
                    logger.warning(
                        "theta=%d deg, q=%.0f%%, prop=%s: only %d pairs; skipping.",
                        theta, q * 100, prop, n_pairs,
                    )
                    continue

                delta_H_similar = delta_H_all[mask]
                mean_deltaH_similar = float(np.mean(delta_H_similar))

                rng = np.random.default_rng(cfg.RANDOM_SEED)
                all_indices = np.arange(len(delta_H_all))
                random_choice = rng.choice(all_indices, size=n_pairs, replace=False)
                random_vals = delta_H_all[random_choice]
                mean_deltaH_random = float(np.mean(random_vals))

                if mean_deltaH_random > 0:
                    Q_H = 1.0 - mean_deltaH_similar / mean_deltaH_random
                else:
                    Q_H = np.nan

                H_similar = np.concatenate([H[idx_i[mask]], H[idx_j[mask]]])
                std_H_similar = float(np.std(H_similar))
                var_H_similar = float(np.var(H_similar))

                if std_H_all > 0:
                    R_H = std_H_similar / std_H_all
                else:
                    R_H = np.nan

                if var_H_all > 0:
                    eta_H = 1.0 - var_H_similar / var_H_all
                else:
                    eta_H = np.nan

                interpretation = _interpret_repeatability(Q_H, R_H, eta_H)

                records.append({
                    "property": prop,
                    "theta": theta,
                    "quantile": q,
                    "epsilon": epsilon,
                    "n_pairs": n_pairs,
                    "mean_deltaH_similar": mean_deltaH_similar,
                    "mean_deltaH_random": mean_deltaH_random,
                    "Q_H": Q_H,
                    "R_H": R_H,
                    "eta_H": eta_H,
                    "interpretation": interpretation,
                })

                if theta == 5 and abs(q - 0.20) < 1e-6 and prop == cfg.PROPERTY_COLS[0]:
                    fig_name = "fig_similar_vs_random_deltaH_box"
                    out_path = os.path.join(cfg.FIGURES_DIR, fig_name)
                    plot_utils.plot_similar_vs_random_box(
                        delta_H_similar, random_vals,
                        title=f"Similar vs Random | theta<{theta} deg, q<{q:.0%}, {prop}",
                        output_path=out_path,
                    )
                    figure_records.append((fig_name, "Similar vs random box plot (representative)"))

    results_df = pd.DataFrame(records)
    if not results_df.empty:
        for prop in cfg.PROPERTY_COLS:
            prop_sub = results_df[results_df["property"] == prop]
            if prop_sub.empty:
                continue

            Q_mat = np.full((len(cfg.THETA_LIST), len(cfg.COMPOSITION_QUANTILES)), np.nan)
            R_mat = np.full((len(cfg.THETA_LIST), len(cfg.COMPOSITION_QUANTILES)), np.nan)
            eta_mat = np.full((len(cfg.THETA_LIST), len(cfg.COMPOSITION_QUANTILES)), np.nan)

            for i, theta in enumerate(cfg.THETA_LIST):
                for j, q in enumerate(cfg.COMPOSITION_QUANTILES):
                    sub = prop_sub[(prop_sub["theta"] == theta) & (prop_sub["quantile"] == q)]
                    if not sub.empty:
                        Q_mat[i, j] = sub["Q_H"].values[0]
                        R_mat[i, j] = sub["R_H"].values[0]
                        eta_mat[i, j] = sub["eta_H"].values[0]

            x_labels = [f"{q:.0%}" for q in cfg.COMPOSITION_QUANTILES]
            y_labels = [f"{t} deg" for t in cfg.THETA_LIST]

            fig_name = f"fig_repeatability_QH_heatmap_{prop}"
            plot_utils.plot_repeatability_heatmap(
                Q_mat, x_labels, y_labels, f"Q_H Heatmap ({prop})",
                os.path.join(cfg.FIGURES_DIR, fig_name), vmin=-1, vmax=1,
            )
            figure_records.append((fig_name, f"Q_H heatmap for {prop}"))

            fig_name = f"fig_repeatability_RH_heatmap_{prop}"
            plot_utils.plot_repeatability_heatmap(
                R_mat, x_labels, y_labels, f"R_H Heatmap ({prop})",
                os.path.join(cfg.FIGURES_DIR, fig_name), vmin=0, vmax=1,
            )
            figure_records.append((fig_name, f"R_H heatmap for {prop}"))

            fig_name = f"fig_repeatability_etaH_heatmap_{prop}"
            plot_utils.plot_repeatability_heatmap(
                eta_mat, x_labels, y_labels, f"eta_H Heatmap ({prop})",
                os.path.join(cfg.FIGURES_DIR, fig_name), vmin=0, vmax=1,
            )
            figure_records.append((fig_name, f"eta_H heatmap for {prop}"))

            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for ax, metric_col, metric_name in zip(
                axes, ["Q_H", "R_H", "eta_H"], ["Q_H", "R_H", "eta_H"]
            ):
                for q in cfg.COMPOSITION_QUANTILES:
                    sub_q = prop_sub[prop_sub["quantile"] == q].sort_values("theta")
                    ax.plot(sub_q["theta"], sub_q[metric_col], marker="o", label=f"q={q:.0%}")
                ax.set_xlabel("Theta (deg)")
                ax.set_ylabel(metric_name)
                ax.set_title(f"{metric_name} vs Theta ({prop})")
                ax.legend()
                ax.grid(True)
            fig.tight_layout()
            base = os.path.join(cfg.FIGURES_DIR, f"fig_repeatability_metrics_vs_threshold_{prop}")
            for fmt in cfg.FIGURE_FORMATS:
                fig.savefig(f"{base}.{fmt}", bbox_inches="tight", format=fmt)
            plt.close(fig)
            figure_records.append(
                (f"fig_repeatability_metrics_vs_threshold_{prop}", f"Repeatability metrics vs threshold for {prop}")
            )

        out_csv = os.path.join(cfg.TABLES_DIR, "repeatability_orientation_composition.csv")
        results_df.to_csv(out_csv, index=False)
        logger.info("Saved repeatability results to %s.", out_csv)

    logger.info("Step 4: Repeatability analysis completed.")
    return results_df, figure_records

#!/usr/bin/env python3
"""Main entry point for the RHEA analysis pipeline."""

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_conditioned_sensitivity
import analysis_correlation
import analysis_repeatability
import config
import data_preprocess
import plot_utils

# Configure logging
log_path = os.path.join(config.LOGS_DIR, "run_log.txt")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def generate_report(step1_df, step2_df, step3_df, step4_df, df_info, output_path):
    """Generate Markdown analysis report.

    Parameters
    ----------
    step1_df, step2_df, step3_df, step4_df : pd.DataFrame or None
        Results from each analysis step.
    df_info : dict
        DataFrame metadata (n_rows, n_cols, columns).
    output_path : str
        Path to write the Markdown report.
    """
    lines = []
    lines.append("# RHEA 分析 Pipeline 报告\n")
    lines.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Section 1: Data info
    lines.append("## 1. 数据基本信息\n")
    lines.append(f"- **样本量**: {df_info['n_rows']}")
    lines.append(f"- **列数**: {df_info['n_cols']}")
    lines.append(f"- **列名**: {', '.join(str(c) for c in df_info['columns'])}")
    lines.append("- **预处理**: 缺失值行已剔除；成分数据经过CLR转换。")
    lines.append("")

    # Section 2: Step 1
    lines.append("## 2. Step 1: 全局相关性分析\n")
    if step1_df is not None and not step1_df.empty:
        lines.append("### 2.1 主要结果摘要\n")
        for prop in config.PROPERTY_COLS:
            sub = step1_df[step1_df["target"] == prop]
            if sub.empty:
                continue
            sub_spearman = sub[sub["method"] == "spearman"]
            if not sub_spearman.empty:
                top = sub_spearman.loc[sub_spearman["correlation"].abs().idxmax()]
                lines.append(
                    f"- **目标变量 {prop}**: 最相关特征为 `{top['feature']}`，"
                    f"Spearman rho={top['correlation']:.3f}，"
                    f"95% CI=[{top['ci_lower']:.3f}, {top['ci_upper']:.3f}]。"
                )
        lines.append("")
        lines.append("### 2.2 CLR与原始成分差异提示")
        notes = step1_df[step1_df["extra_note"].str.contains("闭合效应", na=False)]
        if not notes.empty:
            lines.append(
                f"- 检测到 {len(notes)} 组原始成分与CLR转换后结果存在明显差异（|Delta rho|>0.15），"
                f"提示可能存在**成分闭合效应**，建议优先参考CLR结果。"
            )
        else:
            lines.append(
                "- 原始成分与CLR转换后的相关性方向基本一致，"
                "未检测到明显的成分闭合效应。"
            )
    else:
        lines.append("Step 1 结果为空。")
    lines.append("")

    # Section 3: Step 2
    lines.append("## 3. Step 2: 固定取向下的成分敏感性\n")
    if step2_df is not None and not step2_df.empty:
        lines.append(
            "在取向差小于给定阈值 theta 的样本对中，评估CLR成分距离与性能差异的关联强度。\n"
        )
        for prop in config.PROPERTY_COLS:
            sub = step2_df[step2_df["property"] == prop]
            if sub.empty:
                continue
            lines.append(f"### 3.1 目标变量: {prop}")
            for _, row in sub.iterrows():
                sig_text = (
                    "显著高于随机基线" if row["is_significant"] else "未显著高于随机基线"
                )
                lines.append(
                    f"- theta={row['theta']} deg: n_pairs={row['n_pairs']}, "
                    f"S_C(Pearson)={row['S_C_pearson']:.3f}, "
                    f"S_C(Spearman)={row['S_C_spearman']:.3f}, "
                    f"beta_C={row['beta_C']:.3f}, P95_random={row['p95_random']:.3f}, "
                    f"{sig_text} | *{row['interpretation']}*"
                )
            lines.append("")
    else:
        lines.append("Step 2 结果为空。")
    lines.append("")

    # Section 4: Step 3
    lines.append("## 4. Step 3: 固定成分下的取向敏感性\n")
    if step3_df is not None and not step3_df.empty:
        lines.append(
            "在CLR成分距离小于给定分位数 q 对应阈值 epsilon 的样本对中，"
            "评估取向差与性能差异的关联强度。\n"
        )
        for prop in config.PROPERTY_COLS:
            sub = step3_df[step3_df["property"] == prop]
            if sub.empty:
                continue
            lines.append(f"### 4.1 目标变量: {prop}")
            for _, row in sub.iterrows():
                sig_text = (
                    "显著高于随机基线" if row["is_significant"] else "未显著高于随机基线"
                )
                lines.append(
                    f"- q={row['quantile']:.0%} (epsilon={row['epsilon']:.4f}): "
                    f"n_pairs={row['n_pairs']}, "
                    f"S_g(Pearson)={row['S_g_pearson']:.3f}, "
                    f"S_g(Spearman)={row['S_g_spearman']:.3f}, "
                    f"beta_g={row['beta_g']:.3f}, P95_random={row['p95_random']:.3f}, "
                    f"{sig_text} | *{row['interpretation']}*"
                )
            lines.append("")
    else:
        lines.append("Step 3 结果为空。")
    lines.append("")

    # Section 5: Step 4
    lines.append("## 5. Step 4: 重复性/描述充分性分析\n")
    if step4_df is not None and not step4_df.empty:
        lines.append(
            "在取向差和成分距离均小于阈值的相似样本对中，"
            "评估性能差异是否明显低于随机样本对。\n"
        )
        for prop in config.PROPERTY_COLS:
            sub = step4_df[step4_df["property"] == prop]
            if sub.empty:
                continue
            lines.append(f"### 5.1 目标变量: {prop}")
            for _, row in sub.iterrows():
                lines.append(
                    f"- theta={row['theta']} deg, q={row['quantile']:.0%}: "
                    f"n_pairs={row['n_pairs']}, "
                    f"mean_dH_similar={row['mean_deltaH_similar']:.3f}, "
                    f"mean_dH_random={row['mean_deltaH_random']:.3f}, "
                    f"Q_H={row['Q_H']:.3f}, R_H={row['R_H']:.3f}, "
                    f"eta_H={row['eta_H']:.3f} | *{row['interpretation']}*"
                )
            lines.append("")
    else:
        lines.append("Step 4 结果为空。")
    lines.append("")

    # Section 6: Auto conclusions
    lines.append("## 6. 自动生成的结论段落\n")

    if step2_df is not None and not step2_df.empty:
        for prop in config.PROPERTY_COLS:
            sub = step2_df[step2_df["property"] == prop]
            if sub.empty:
                continue
            best = sub.loc[sub["S_C_spearman"].abs().idxmax()]
            abs_sc = abs(best["S_C_spearman"])
            if abs_sc < 0.1:
                strength = "很弱"
                sensitivity_desc = "极不敏感"
            elif abs_sc < 0.3:
                strength = "弱"
                sensitivity_desc = "较弱敏感"
            elif abs_sc < 0.5:
                strength = "较明显"
                sensitivity_desc = "中等敏感"
            else:
                strength = "强烈"
                sensitivity_desc = "高度敏感"
            sig_flag = "并" if best["is_significant"] else "但并"
            lines.append(
                f"- **固定取向条件（{prop}）**: 成分距离与性能差异表现出{strength}相关，"
                f"{sig_flag}未显著高于随机基线，说明局部性能对成分波动具有{sensitivity_desc}。"
            )

    if step3_df is not None and not step3_df.empty:
        for prop in config.PROPERTY_COLS:
            sub = step3_df[step3_df["property"] == prop]
            if sub.empty:
                continue
            best = sub.loc[sub["S_g_spearman"].abs().idxmax()]
            abs_sg = abs(best["S_g_spearman"])
            if abs_sg < 0.1:
                strength = "很弱"
                contrib = "有限"
            elif abs_sg < 0.3:
                strength = "弱"
                contrib = "比较有限"
            elif abs_sg < 0.5:
                strength = "较明显"
                contrib = "较明显"
            else:
                strength = "强烈"
                contrib = "明显"
            lines.append(
                f"- **固定成分条件（{prop}）**: 取向差与性能差异相关性{strength}，"
                f"说明取向对当前数据中的性能变化贡献{contrib}。"
            )

    if step4_df is not None and not step4_df.empty:
        for prop in config.PROPERTY_COLS:
            sub = step4_df[step4_df["property"] == prop]
            if sub.empty:
                continue
            best = sub.loc[sub["Q_H"].idxmax()]
            Q_H = float(best["Q_H"])
            if Q_H < 0.1:
                desc_ability = "很弱的描述能力"
            elif Q_H < 0.3:
                desc_ability = "较弱的描述能力"
            elif Q_H < 0.5:
                desc_ability = "一定的描述能力"
            else:
                desc_ability = "较强的描述能力"
            lines.append(
                f"- **取向+成分充分性（{prop}）**: 当取向和成分均相近时，"
                f"性能差异相较随机样本对降低了 {Q_H*100:.1f}%，"
                f"说明取向+成分组合具有{desc_ability}。"
            )
            eta = float(best["eta_H"])
            if eta < 0.5:
                lines.append(
                    "  - **提示**: 相似组内波动仍较明显"
                    f"（eta_H={eta:.3f}），可能还需要引入晶界距离、KAM、GND、"
                    "HAGB/LAGB密度、析出相或残余应力等微结构特征。"
                )
            else:
                lines.append(
                    "  - **提示**: 相似组内波动已得到较好解释"
                    f"（eta_H={eta:.3f}），取向+成分组合具有较强的描述充分性。"
                )

    lines.append("")
    lines.append("---")
    lines.append("*报告由 RHEA Analysis Pipeline 自动生成。*")
    lines.append("")

    report_text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info("Report written to %s", output_path)


def main():
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("RHEA Analysis Pipeline Starting")
    logger.info("=" * 60)

    # 1. Create output directories
    config.ensure_output_dirs()
    logger.info("Output directory: %s", config.OUTPUT_DIR)

    # 2. Set random seed
    np.random.seed(config.RANDOM_SEED)
    logger.info("Random seed set to %d", config.RANDOM_SEED)

    # 3. Load data
    logger.info("Loading data from DuckDB...")
    df = data_preprocess.load_data(config.DB_PATH)
    df_info = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": list(df.columns),
    }
    logger.info("Loaded %d rows, %d columns.", df_info["n_rows"], df_info["n_cols"])

    # 4. Preprocess
    required_cols = config.ELEMENT_COLS + config.PROPERTY_COLS + config.ORIENTATION_COLS
    df, dropped = data_preprocess.handle_missing_values(df, required_cols)
    logger.info("Dropped %d rows with missing values.", dropped)

    # CLR transform
    df = data_preprocess.clr_transform(df)
    logger.info("CLR transformation completed.")

    # Save intermediate
    intermediate_path = os.path.join(config.TABLES_DIR, "preprocessed_data.parquet")
    data_preprocess.save_intermediate(df, intermediate_path)

    # 5. Step 1: Global correlation
    logger.info("Step 1: Global correlation analysis...")
    step1_result = analysis_correlation.run_global_correlation(df)
    if isinstance(step1_result, tuple):
        step1_df, step1_figs = step1_result
    else:
        step1_df = step1_result
        step1_figs = []
        try:
            step1_figs_path = os.path.join(config.TABLES_DIR, "figure_list_step1.csv")
            if os.path.exists(step1_figs_path):
                step1_figs_df = pd.read_csv(step1_figs_path)
                step1_figs = list(zip(step1_figs_df["figure_name"], step1_figs_df["description"]))
        except Exception as exc:
            logger.warning("Could not recover Step 1 figure list: %s", exc)
    logger.info("Step 1 completed. %d figures tracked.", len(step1_figs))

    # 6. Step 2: Composition sensitivity
    logger.info("Step 2: Composition sensitivity under fixed orientation...")
    step2_df, step2_figs = analysis_conditioned_sensitivity.compute_composition_sensitivity(df)
    logger.info("Step 2 completed. %d figures generated.", len(step2_figs))

    # 7. Step 3: Orientation sensitivity
    logger.info("Step 3: Orientation sensitivity under fixed composition...")
    step3_df, step3_figs = analysis_conditioned_sensitivity.compute_orientation_sensitivity(df)
    logger.info("Step 3 completed. %d figures generated.", len(step3_figs))

    # 8. Step 4: Repeatability
    logger.info("Step 4: Repeatability analysis...")
    step4_df, step4_figs = analysis_repeatability.compute_repeatability_metrics(df)
    logger.info("Step 4 completed. %d figures generated.", len(step4_figs))

    # 9. Merge figure records
    all_figs = step1_figs + step2_figs + step3_figs + step4_figs
    plot_utils.save_figure_list(all_figs, os.path.join(config.TABLES_DIR, "figure_list.csv"))

    # 10. Generate report
    logger.info("Generating analysis report...")
    report_path = os.path.join(config.REPORTS_DIR, "analysis_report.md")
    generate_report(step1_df, step2_df, step3_df, step4_df, df_info, report_path)
    logger.info("Report saved to %s", report_path)

    elapsed = time.time() - start_time
    logger.info("Pipeline completed in %.1fs.", elapsed)
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.exception("Pipeline failed with exception: %s", exc)
        raise

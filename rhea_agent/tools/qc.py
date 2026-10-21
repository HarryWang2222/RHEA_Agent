"""确定性 QC 规则模块。

所有规则由程序执行（非 LLM），输出可并入 ToolResult.qc_metrics，
状态遵循 Pass / Warning / Fail 三级：
- Fail：违反硬性约束（行数为 0、NaN 比例超阈值、sample_id 跨表不一致等）；
- Warning：可继续但需关注（少量 NaN、配准距离偏高等）。

阈值均为模块级常量，修改阈值属高影响操作（需人工确认）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from rhea_agent.runtime.audit import PROJECT_ROOT
from rhea_agent.runtime.result import ToolStatus

CODES_DIR = PROJECT_ROOT / "codes_for_rhea"

# ---- QC 阈值（核心质量阈值，修改需人工确认）----
NAN_RATIO_FAIL = 0.05      # 元素/特征列 NaN 比例超过 5% 判 Fail
NAN_RATIO_WARN = 0.001     # 超过 0.1% 判 Warning
MATCH_DIST_WARN_UM = 2.0   # EBSD 配准 match_distance 中位数 Warning 阈值（µm）
MATCH_DIST_FAIL_UM = 10.0  # 中位数 Fail 阈值（µm）
COMPARE_RTOL = 1e-6        # 数值对照相对容差
COMPARE_ATOL = 1e-9        # 数值对照绝对容差


def table_row_counts(db_path: str | Path) -> dict[str, int]:
    """只读统计数据库各表行数。"""
    with duckdb.connect(str(db_path), read_only=True) as conn:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        return {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                for t in tables}


def nan_ratios(db_path: str | Path, table: str, columns: list[str]) -> dict[str, float]:
    """只读计算指定表各列 NaN 比例。"""
    out: dict[str, float] = {}
    with duckdb.connect(str(db_path), read_only=True) as conn:
        total = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        if total == 0:
            return {c: 1.0 for c in columns}
        for c in columns:
            n = conn.execute(
                f'SELECT COUNT(*) FROM "{table}" WHERE "{c}" IS NULL'
            ).fetchone()[0]
            out[c] = n / total
    return out


def sample_id_consistency(db_path: str | Path) -> dict[str, Any]:
    """复用 init_schema.check_consistency 的只读一致性检查（不修复）。"""
    if str(CODES_DIR) not in sys.path:
        sys.path.insert(0, str(CODES_DIR))
    from init_schema import check_consistency  # 纯 SELECT，read_only 连接可运行
    with duckdb.connect(str(db_path), read_only=True) as conn:
        report = check_consistency(conn)
    report["id_sets_size"] = None
    return report


def match_distance_summary(db_path: str | Path) -> dict[str, Any]:
    """EBSDFeatures.match_distance_um 摘要统计与 QC 状态。"""
    with duckdb.connect(str(db_path), read_only=True) as conn:
        try:
            row = conn.execute(
                "SELECT COUNT(*), COUNT(match_distance_um), "
                "MIN(match_distance_um), MEDIAN(match_distance_um), "
                "MAX(match_distance_um) FROM EBSDFeatures"
            ).fetchone()
        except Exception:
            return {"available": False}
    total, matched, dmin, dmedian, dmax = row
    result: dict[str, Any] = {
        "available": True, "total_rows": total, "matched_rows": matched,
        "unmatched_rows": total - matched,
        "min_um": dmin, "median_um": dmedian, "max_um": dmax,
    }
    if dmedian is None:
        result["status"] = ToolStatus.WARNING.value
    elif dmedian > MATCH_DIST_FAIL_UM:
        result["status"] = ToolStatus.FAIL.value
    elif dmedian > MATCH_DIST_WARN_UM:
        result["status"] = ToolStatus.WARNING.value
    else:
        result["status"] = ToolStatus.PASS.value
    return result


def nan_ratio_status(ratios: dict[str, float]) -> str:
    """按阈值聚合 NaN 比例状态。"""
    worst = max(ratios.values(), default=0.0)
    if worst > NAN_RATIO_FAIL:
        return ToolStatus.FAIL.value
    if worst > NAN_RATIO_WARN:
        return ToolStatus.WARNING.value
    return ToolStatus.PASS.value


def compare_parquet(baseline: str | Path, candidate: str | Path,
                    rtol: float = COMPARE_RTOL, atol: float = COMPARE_ATOL
                    ) -> dict[str, Any]:
    """数值一致性对照：逐列 allclose + 行数一致性。

    返回含 per_column 最大绝对差、allclose 标志、整体 status 的字典。
    仅比较两文件共有的数值列；非数值列要求完全相等。
    """
    df_base = pd.read_parquet(baseline)
    df_cand = pd.read_parquet(candidate)
    report: dict[str, Any] = {
        "baseline": str(baseline), "candidate": str(candidate),
        "rows_baseline": len(df_base), "rows_candidate": len(df_cand),
        "row_count_match": len(df_base) == len(df_cand),
        "columns_baseline": list(df_base.columns),
        "columns_candidate": list(df_cand.columns),
        "per_column": {}, "status": ToolStatus.PASS.value,
    }
    common = [c for c in df_base.columns if c in df_cand.columns]
    report["missing_in_candidate"] = [c for c in df_base.columns if c not in df_cand.columns]
    if not report["row_count_match"] or report["missing_in_candidate"]:
        report["status"] = ToolStatus.FAIL.value
        return report
    for col in common:
        b, c = df_base[col], df_cand[col]
        if pd.api.types.is_numeric_dtype(b) and pd.api.types.is_numeric_dtype(c):
            b_arr = b.to_numpy(dtype=float, na_value=np.nan)
            c_arr = c.to_numpy(dtype=float, na_value=np.nan)
            both_nan = np.isnan(b_arr) & np.isnan(c_arr)
            ok = np.allclose(b_arr, c_arr, rtol=rtol, atol=atol, equal_nan=True)
            diff = np.nanmax(np.abs(b_arr - c_arr)) if not np.all(both_nan) else 0.0
            report["per_column"][col] = {"allclose": bool(ok), "max_abs_diff": float(diff)}
        else:
            ok = b.equals(c)
            report["per_column"][col] = {"equal": bool(ok)}
        if not ok:
            report["status"] = ToolStatus.FAIL.value
    return report


def rollup_status(*statuses: str) -> ToolStatus:
    """聚合多个 QC 状态：任一 Fail 则 Fail，任一 Warning 则 Warning。"""
    if ToolStatus.FAIL.value in statuses:
        return ToolStatus.FAIL
    if ToolStatus.WARNING.value in statuses:
        return ToolStatus.WARNING
    return ToolStatus.PASS

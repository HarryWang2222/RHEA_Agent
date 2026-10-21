"""
calc_ebsd_features.py
=====================
从 EBSD 像素数据中为每个 NanoInd 压痕点提取结构特征，并写入 DuckDB 的 ``EBSDFeatures`` 表。

当前版本支持的提取器：
- ``orientation``：最近邻 EBSD 像素的取向四元数（考虑 cubic 对称性）。

可扩展设计
----------
新增特征类型时，只需实现对应的提取函数并在 ``FEATURE_EXTRACTORS`` 字典中注册。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from config_loader import get_active_sample_name, get_ebsd_features_config
from ebsd_orientation_encoding import OrientationEncoder


# =============================================================================
# 可配置默认值
# =============================================================================

DB_DIRECTORY = Path("../data/database")
FEATURE_TABLE_NAME = "Features"
EBSD_PIXEL_TABLE_NAME = "ebsd_pixels"
OUTPUT_TABLE_NAME = "EBSDFeatures"


# =============================================================================
# 特征提取器注册表
# =============================================================================

def extract_orientation_features(
    features_df: pd.DataFrame,
    ebsd_df: pd.DataFrame,
    tree: KDTree,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """
    为每个压痕点提取最近邻 EBSD 像素的取向特征。

    Parameters
    ----------
    features_df : pd.DataFrame
        来自 ``Features`` 表的 ``sample_id, RelX, RelY``。
    ebsd_df : pd.DataFrame
        来自 ``ebsd_pixels`` 表的像素级数据。
    tree : scipy.spatial.KDTree
        基于 ``ebsd_df[['rel_x', 'rel_y']]`` 构建的 KDTree。
    cfg : dict[str, Any]
        样品级 ``ebsd_features`` 配置。

    Returns
    -------
    pd.DataFrame
        包含 ``sample_id``、EBSD 像素属性、取向四元数和匹配距离的 DataFrame。
        行数与 ``features_df`` 完全一致；未匹配到像素时以 NaN 填充。
    """
    k = min(int(cfg.get("k_neighbors", 1)), len(ebsd_df))
    if k <= 0:
        k = 1
    max_dist = cfg.get("max_distance_um")
    symmetry = cfg.get("symmetry", "cubic")
    degrees = bool(cfg.get("euler_in_degrees", True))

    encoder = OrientationEncoder(symmetry=symmetry)

    query_coords = features_df[["RelX", "RelY"]].values.astype(float)
    distance_upper_bound = max_dist if max_dist is not None else np.inf

    # 查询最近邻；k=1 时返回一维数组，k>1 时返回二维数组
    if k == 1:
        distances, indices = tree.query(query_coords, k=1, distance_upper_bound=distance_upper_bound)
        distances = np.atleast_1d(distances)
        indices = np.atleast_1d(indices)
    else:
        distances, indices = tree.query(query_coords, k=k, distance_upper_bound=distance_upper_bound)

    n = len(features_df)
    matched_indices = np.full(n, -1, dtype=int)
    match_distances = np.full(n, np.nan, dtype=float)

    n_ebsd = len(ebsd_df)
    if k == 1:
        valid = np.isfinite(distances) & (indices >= 0) & (indices < n_ebsd)
        if max_dist is not None:
            valid = valid & (distances <= max_dist)
        matched_indices[valid] = indices[valid]
        match_distances[valid] = distances[valid]
    else:
        for i in range(n):
            row_d = np.atleast_1d(distances[i])
            row_idx = np.atleast_1d(indices[i])
            # 选择第一个满足距离约束的邻居
            mask = np.isfinite(row_d) & (row_idx >= 0) & (row_idx < n_ebsd)
            if max_dist is not None:
                mask = mask & (row_d <= max_dist)
            if np.any(mask):
                first = int(np.argmax(mask))
                matched_indices[i] = int(row_idx[first])
                match_distances[i] = float(row_d[first])

    # 准备输出列
    out: dict[str, Any] = {
        "sample_id": features_df["sample_id"].values,
        "ebsd_pixel_idx": np.full(n, np.nan, dtype=float),
        "ebsd_grain_id": np.full(n, np.nan, dtype=float),
        "ebsd_phase": np.full(n, np.nan, dtype=float),
        "ebsd_mis2mean": np.full(n, np.nan, dtype=float),
        "ori_q0": np.full(n, np.nan, dtype=float),
        "ori_q1": np.full(n, np.nan, dtype=float),
        "ori_q2": np.full(n, np.nan, dtype=float),
        "ori_q3": np.full(n, np.nan, dtype=float),
        "match_distance_um": match_distances,
    }

    valid_mask = matched_indices >= 0
    if np.any(valid_mask):
        matched_pixels = ebsd_df.iloc[matched_indices[valid_mask]]
        out["ebsd_pixel_idx"][valid_mask] = matched_pixels["pixel_idx"].values.astype(float)
        out["ebsd_grain_id"][valid_mask] = matched_pixels["grain_id"].values.astype(float)
        out["ebsd_phase"][valid_mask] = matched_pixels["phase"].values.astype(float)
        out["ebsd_mis2mean"][valid_mask] = matched_pixels["mis2mean"].values.astype(float)

        phi1 = matched_pixels["phi1"].values.astype(float)
        Phi = matched_pixels["Phi"].values.astype(float)
        phi2 = matched_pixels["phi2"].values.astype(float)
        quat = encoder.encode(phi1, Phi, phi2, degrees=degrees)

        out["ori_q0"][valid_mask] = quat[:, 0]
        out["ori_q1"][valid_mask] = quat[:, 1]
        out["ori_q2"][valid_mask] = quat[:, 2]
        out["ori_q3"][valid_mask] = quat[:, 3]

    result = pd.DataFrame(out)
    result["ebsd_pixel_idx"] = result["ebsd_pixel_idx"].astype("Int64")
    result["ebsd_grain_id"] = result["ebsd_grain_id"].astype("Int64")
    result["ebsd_phase"] = result["ebsd_phase"].astype("Int64")
    return result


FEATURE_EXTRACTORS: dict[str, Any] = {
    "orientation": extract_orientation_features,
}


# =============================================================================
# 路径与数据库工具
# =============================================================================

def resolve_db_path(sample_name: str, db_path: str | Path | None = None) -> Path:
    """
    解析数据库路径。

    Parameters
    ----------
    sample_name : str
        样品名。
    db_path : str | Path | None, optional
        显式指定的数据库路径。若为 None，则按默认规则推断。

    Returns
    -------
    Path
        解析后的数据库文件路径。
    """
    if db_path is not None:
        return Path(db_path)
    return DB_DIRECTORY / f"{sample_name.lower()}.db"


def check_required_tables(conn: duckdb.DuckDBPyConnection) -> None:
    """检查数据库中是否存在所需的 ``Features`` 和 ``ebsd_pixels`` 表。"""
    tables = conn.execute("SHOW TABLES").fetchdf()["name"].tolist()
    missing = []
    for name in (FEATURE_TABLE_NAME, EBSD_PIXEL_TABLE_NAME):
        if name not in tables:
            missing.append(name)
    if missing:
        raise RuntimeError(f"数据库中缺少必需的表: {missing}")


def check_required_columns(conn: duckdb.DuckDBPyConnection) -> None:
    """检查所需列是否存在于对应表中。"""
    feature_cols = {
        row[1] for row in conn.execute(f"PRAGMA table_info({FEATURE_TABLE_NAME})").fetchall()
    }
    ebsd_cols = {
        row[1] for row in conn.execute(f"PRAGMA table_info({EBSD_PIXEL_TABLE_NAME})").fetchall()
    }

    required_features = {"sample_id", "RelX", "RelY"}
    required_ebsd = {
        "pixel_idx", "rel_x", "rel_y", "phi1", "Phi", "phi2",
        "grain_id", "phase", "mis2mean",
    }

    missing_features = required_features - feature_cols
    missing_ebsd = required_ebsd - ebsd_cols
    if missing_features:
        raise RuntimeError(
            f"{FEATURE_TABLE_NAME} 表缺少列: {sorted(missing_features)}"
        )
    if missing_ebsd:
        raise RuntimeError(
            f"{EBSD_PIXEL_TABLE_NAME} 表缺少列: {sorted(missing_ebsd)}"
        )


# =============================================================================
# 主流程
# =============================================================================

def run_extraction(sample_name: str, db_path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """
    根据配置依次调用启用的特征提取器并返回合并结果。

    当前 ``v1`` 只支持单个提取器（orientation），因此直接返回其输出。
    若未来启用多个提取器，可在此函数中将各提取器结果按 ``sample_id`` 合并。
    """
    enabled = list(cfg.get("enabled_extractors", ["orientation"]))
    if not enabled:
        raise ValueError("配置中未启用任何 EBSD 特征提取器 (enabled_extractors)。")

    with duckdb.connect(str(db_path)) as conn:
        check_required_tables(conn)
        check_required_columns(conn)

        features_df = conn.execute(
            f'SELECT sample_id, RelX, RelY FROM {FEATURE_TABLE_NAME} ORDER BY sample_id'
        ).fetchdf()

        ebsd_df = conn.execute(
            f"""
            SELECT
                pixel_idx, rel_x, rel_y,
                phi1, Phi, phi2,
                grain_id, phase, mis2mean
            FROM {EBSD_PIXEL_TABLE_NAME}
            WHERE rel_x IS NOT NULL AND rel_y IS NOT NULL
            """
        ).fetchdf()

    if features_df.empty:
        raise RuntimeError(f"{FEATURE_TABLE_NAME} 表为空，无压痕点可处理。")
    if ebsd_df.empty:
        raise RuntimeError(
            f"{EBSD_PIXEL_TABLE_NAME} 表为空或 rel_x/rel_y 全为 NULL，无法匹配。"
        )

    ebsd_coords = ebsd_df[["rel_x", "rel_y"]].values.astype(float)
    tree = KDTree(ebsd_coords)

    results: list[pd.DataFrame] = []
    for extractor_name in enabled:
        if extractor_name not in FEATURE_EXTRACTORS:
            raise ValueError(f"未知的 EBSD 特征提取器: {extractor_name!r}")
        extractor = FEATURE_EXTRACTORS[extractor_name]
        df_part = extractor(features_df, ebsd_df, tree, cfg)
        results.append(df_part)

    # 当前仅单个提取器；保留合并逻辑以备扩展
    if len(results) == 1:
        merged = results[0]
    else:
        merged = results[0]
        for other in results[1:]:
            merged = merged.merge(other, on="sample_id", how="outer")
        merged = merged.sort_values("sample_id").reset_index(drop=True)

    return merged


def write_ebsd_features(
    conn: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
    db_path: Path,
    sample_name: str,
) -> None:
    """
    将特征 DataFrame 通过 Parquet 中转写入数据库的 ``EBSDFeatures`` 表。

    先写入 ``<sample_name>_ebsd_features.parquet``，再通过
    ``CREATE OR REPLACE TABLE ... AS SELECT * FROM read_parquet(...)`` 加载到 DuckDB。
    最后尝试为 ``sample_id`` 添加 PRIMARY KEY，失败则退为 UNIQUE INDEX。
    """
    parquet_path = db_path.parent / f"{sample_name.lower()}_ebsd_features.parquet"
    df.to_parquet(str(parquet_path), index=False, engine="pyarrow")

    conn.execute(
        f"CREATE OR REPLACE TABLE {OUTPUT_TABLE_NAME} AS "
        f"SELECT * FROM read_parquet(?)",
        [str(parquet_path)],
    )

    try:
        conn.execute(f"ALTER TABLE {OUTPUT_TABLE_NAME} ADD PRIMARY KEY (sample_id)")
    except Exception:
        conn.execute(
            f"CREATE UNIQUE INDEX idx_{OUTPUT_TABLE_NAME}_sample_id "
            f"ON {OUTPUT_TABLE_NAME}(sample_id)"
        )


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="从 EBSD 数据中为 NanoInd 压痕点提取结构特征并写入 EBSDFeatures 表。",
        epilog=(
            "示例:\n"
            "  python calc_ebsd_features.py --sample UFH1\n"
            "  python calc_ebsd_features.py --db-path ../data/database/ufh1.db --sample UFH1\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="样品名。默认读取 config.json 中的 active_sample。",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="目标 DuckDB 数据库路径。默认按 --sample 推断为 ../data/database/<sample>.db。",
    )
    args = parser.parse_args()

    sample_name = args.sample
    if sample_name is None:
        sample_name = get_active_sample_name()

    db_path = resolve_db_path(sample_name, args.db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    cfg = get_ebsd_features_config(sample_name)

    df = run_extraction(sample_name, db_path, cfg)

    with duckdb.connect(str(db_path)) as conn:
        write_ebsd_features(conn, df, db_path, sample_name)

    matched = int(df["ebsd_pixel_idx"].notna().sum())
    total = len(df)
    mean_dist = float(df["match_distance_um"].mean())
    print(
        f"已在 {db_path} 中创建/更新表 {OUTPUT_TABLE_NAME}，"
        f"共写入 {total} 条记录（成功匹配 {matched} 条）。"
    )
    print(f"平均匹配距离: {mean_dist:.3f} μm")


if __name__ == "__main__":
    main()

"""基于 DuckDB 的 RHEA 样本数据加载工具。

提供样本扫描、完整数据加载、EDS 热图数据加载、数值列提取及单点详情查询等功能。
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from codes_for_rhea.ebsd_alignment import compute_ipf_colors
from codes_for_rhea.gui.config import ELEMENTS


def scan_samples(db_dir: Path) -> list[str]:
    """扫描数据库目录，返回所有样本名称的有序列表。

    样本名定义为目录中 ``*.db`` 文件的不含后缀文件名（stem）。

    Parameters
    ----------
    db_dir:
        存放 DuckDB 数据库文件的目录。

    Returns
    -------
    list[str]
        按字母排序的样本名称列表。

    Raises
    ------
    FileNotFoundError
        若 ``db_dir`` 目录不存在。
    """
    if not db_dir.exists():
        raise FileNotFoundError(f"Database directory not found: {db_dir}")

    samples = sorted({p.stem for p in db_dir.glob("*.db")})
    return samples


def load_sample_data(sample_name: str, db_dir: Path) -> pd.DataFrame:
    """加载指定样本的完整数据集。

    通过 JOIN 合并 ``Features`` 表与 ``PhysicalDescriptors`` 表；
    若 ``PhysicalDescriptors`` 不存在，则仅返回 ``Features`` 数据并发出警告。

    Parameters
    ----------
    sample_name:
        数据库文件名（不含 ``.db`` 后缀），例如 ``"test"`` 或 ``"UFH1"``。
    db_dir:
        存放 DuckDB 数据库文件的目录。

    Returns
    -------
    pd.DataFrame
        包含 ``Features`` 所有列以及 20 个物理描述符列的 DataFrame。
    """
    db_path = db_dir / f"{sample_name}.db"
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}

        if "PhysicalDescriptors" not in tables:
            warnings.warn(
                f"'{sample_name}' lacks PhysicalDescriptors; returning Features only.",
                stacklevel=2,
            )
            df = con.execute("SELECT * FROM Features ORDER BY sample_id").fetchdf()
            return df

        query = """
            SELECT * EXCLUDE(d.sample_id)
            FROM Features AS f
            JOIN PhysicalDescriptors AS d ON f.sample_id = d.sample_id
            ORDER BY f.sample_id
        """
        df = con.execute(query).fetchdf()
    finally:
        con.close()

    return df


def load_eds_original_for_heatmap(
    sample_name: str, element: str, db_dir: Path
) -> pd.DataFrame:
    """从 ``EDS_original`` 表加载像素级 EDS 数据，用于热图渲染。

    Parameters
    ----------
    sample_name:
        数据库文件名（不含 ``.db`` 后缀）。
    element:
        要读取的元素列名，例如 ``"HF"``、``"NB"`` 等。
    db_dir:
        存放 DuckDB 数据库文件的目录。

    Returns
    -------
    pd.DataFrame
        包含三列：``RelX``、``RelY``、``value``。

    Raises
    ------
    ValueError
        若 ``element`` 不在允许的元素列表中。
    FileNotFoundError
        若数据库文件不存在。
    RuntimeError
        若 ``EDS_original`` 表不存在。
    """
    if element not in ELEMENTS:
        raise ValueError(f"Invalid element '{element}'. Must be one of: {ELEMENTS}")

    db_path = db_dir / f"{sample_name}.db"
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "EDS_original" not in tables:
            raise RuntimeError(
                f"'{sample_name}' does not contain an 'EDS_original' table. "
                f"Available tables: {sorted(tables)}"
            )

        query = f'SELECT RelX, RelY, "{element}" AS value FROM EDS_original'
        df = con.execute(query).fetchdf()
    finally:
        con.close()

    return df


def get_numeric_columns(
    df: pd.DataFrame, exclude: list[str] | None = None
) -> list[str]:
    """返回适合用于散点颜色映射的数值列名称列表。

    默认排除 ``sample_id`` 列；额外通过 ``exclude`` 参数指定需排除的列。

    Parameters
    ----------
    df:
        待检查的 DataFrame。
    exclude:
        除 ``sample_id`` 外额外需要排除的列名列表。

    Returns
    -------
    list[str]
        按字母排序的数值列名列表。
    """
    exclude = set(exclude or [])
    exclude.add("sample_id")

    numeric_cols = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)

    return sorted(numeric_cols)


def get_point_detail(sample_name: str, sample_id: int, db_dir: Path) -> dict[str, Any]:
    """查询单个压痕点的完整信息。

    结果通过 JOIN 合并 ``Features``、``PhysicalDescriptors`` 以及 ``merged_data``
    （LEFT JOIN），以便在存在时展示原始计数数据。

    Parameters
    ----------
    sample_name:
        数据库文件名（不含 ``.db`` 后缀）。
    sample_id:
        压痕点的 0 起始标识符。
    db_dir:
        存放 DuckDB 数据库文件的目录。

    Returns
    -------
    dict[str, Any]
        该点的所有标量字段，以列名为键。

    Raises
    ------
    FileNotFoundError
        若数据库文件不存在。
    ValueError
        若 ``sample_id`` 在数据库中不存在。
    """
    db_path = db_dir / f"{sample_name}.db"
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}

        has_pd = "PhysicalDescriptors" in tables
        has_md = "merged_data" in tables

        select_parts = ["f.*"]
        join_parts = []

        if has_pd:
            select_parts.append("d.* EXCLUDE(sample_id)")
            join_parts.append(
                "JOIN PhysicalDescriptors AS d ON f.sample_id = d.sample_id"
            )

        if has_md:
            select_parts.append("m.HF AS m_HF, m.NB AS m_NB, m.TA AS m_TA, m.TI AS m_TI, m.ZR AS m_ZR")
            join_parts.append(
                "LEFT JOIN merged_data AS m ON f.sample_id = m.sample_id"
            )

        query = f"""
            SELECT {', '.join(select_parts)}
            FROM Features AS f
            {' '.join(join_parts)}
            WHERE f.sample_id = ?
            LIMIT 1
        """
        df = con.execute(query, [sample_id]).fetchdf()
    finally:
        con.close()

    if df.empty:
        raise ValueError(f"sample_id={sample_id} not found in '{sample_name}'")

    # 转换为 Python 原生标量类型，便于前端展示
    record = {}
    for col in df.columns:
        val = df[col].iloc[0]
        if pd.isna(val):
            record[col] = None
        elif isinstance(val, (int, float)):
            record[col] = val
        else:
            record[col] = str(val)

    return record


def load_ebsd_ipf_image(
    sample_name: str, db_dir: Path
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """加载指定样本的 EBSD IPF 反极图图像。

    从 DuckDB ``ebsd_pixels`` 表读取 Bunge 欧拉角及相对坐标，
    计算 IPF 颜色并构建规则网格 RGB 图像。

    Parameters
    ----------
    sample_name:
        数据库文件名（不含 ``.db`` 后缀）。
    db_dir:
        存放 DuckDB 数据库文件的目录。

    Returns
    -------
    tuple[np.ndarray, tuple[float, float, float, float]] | None
        若 ``ebsd_pixels`` 表存在且包含 ``rel_x``/``rel_y`` 列，
        返回 ``(rgb_image, extent)``；否则返回 ``None``（静默跳过）。
    """
    db_path = db_dir / f"{sample_name}.db"
    if not db_path.exists():
        return None

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "ebsd_pixels" not in tables:
            return None

        col_info = con.execute("PRAGMA table_info(ebsd_pixels)").fetchall()
        col_names = {row[1] for row in col_info}
        required_cols = {"rel_x", "rel_y", "phi1", "Phi", "phi2"}
        if not required_cols.issubset(col_names):
            return None

        df = con.execute(
            "SELECT rel_x, rel_y, phi1, Phi, phi2 FROM ebsd_pixels"
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        return None

    rel_x_values = df["rel_x"].values.astype(float)
    rel_y_values = df["rel_y"].values.astype(float)
    phi1 = df["phi1"].values.astype(float)
    Phi = df["Phi"].values.astype(float)
    phi2 = df["phi2"].values.astype(float)

    valid_mask = np.isfinite(rel_x_values) & np.isfinite(rel_y_values)
    if not np.any(valid_mask):
        return None
    rel_x_values = rel_x_values[valid_mask]
    rel_y_values = rel_y_values[valid_mask]
    phi1 = phi1[valid_mask]
    Phi = Phi[valid_mask]
    phi2 = phi2[valid_mask]

    x_unique = np.unique(rel_x_values)
    y_unique = np.unique(rel_y_values)
    n_cols = len(x_unique)
    n_rows = len(y_unique)

    rgb = compute_ipf_colors(phi1, Phi, phi2)

    rgb_image = np.full((n_rows, n_cols, 3), 0.5, dtype=np.float32)

    x_idx = np.searchsorted(x_unique, rel_x_values)
    y_idx = np.searchsorted(y_unique, rel_y_values)

    rgb_image[y_idx, x_idx] = rgb

    extent = (
        float(x_unique[0]),
        float(x_unique[-1]),
        float(y_unique[0]),
        float(y_unique[-1]),
    )

    return rgb_image, extent

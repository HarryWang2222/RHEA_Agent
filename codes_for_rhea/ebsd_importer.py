"""
ebsd_importer.py
================
将 MTEX 处理后的 EBSD HDF5 (.h5) 数据导入到已有的 DuckDB 数据库中。

本模块读取 MTEX batchProcessEBSD.m 输出的标准 HDF5 文件，在目标 .db 中
创建/重建 ebsd_pixels、ebsd_grains、ebsd_boundaries、ebsd_meta 四张表。

新增相对坐标列（由 ebsd_alignment.py 后续填充）：
- ebsd_pixels.rel_x / rel_y      : 像素在整体拼接坐标系中的相对坐标（μm）
- ebsd_grains.centroid_rel_x / centroid_rel_y
                                 : 晶粒质心在拼接坐标系中的相对坐标（μm）
- ebsd_boundaries.mid_point_rel_x / mid_point_rel_y
                                 : 晶界中点在拼接坐标系中的相对坐标（μm）

依赖: duckdb, h5py, numpy, pandas
运行路径: 须从 codes_for_rhea/ 目录内运行
"""

import os
import warnings
import argparse

import numpy as np
import pandas as pd
import duckdb
import h5py


def _read_hdf5_data(h5_path: str) -> dict:
    """读取 HDF5 文件，返回嵌套字典。

    读取路径严格如下：
    - /ebsd/pixel/phi1, Phi, phi2, grainId, mis2mean, phase, x, y
    - /grains/grainId, phi1, Phi, phi2, GOS, area, eqDiameter,
      aspectRatio, shapeFactor, numNeighbors, numPixel, centroidX, centroidY
    - /boundaries/grainId1, grainId2, misorientationAngle, length, midPointX, midPointY
    - 元数据：遍历 HDF5 根属性（/）和 /meta 组属性，收集为字典。

    对于缺失的组/数据集，用 warnings.warn 提示并返回空数组或空字典，不抛异常。
    """
    data = {
        "pixel": {},
        "grains": {},
        "boundaries": {},
        "meta": {},
    }

    with h5py.File(h5_path, "r") as f:
        # pixel 数据
        pixel_keys = [
            "phi1", "Phi", "phi2", "grainId", "mis2mean", "phase", "x", "y"
        ]
        if "ebsd" in f and "pixel" in f["ebsd"]:
            pixel_grp = f["ebsd/pixel"]
            for key in pixel_keys:
                if key in pixel_grp:
                    data["pixel"][key] = np.array(pixel_grp[key]).ravel()
                else:
                    warnings.warn(f"HDF5 中缺失数据集 /ebsd/pixel/{key}，跳过该字段。")
                    data["pixel"][key] = np.array([])
        else:
            warnings.warn("HDF5 中缺失 /ebsd/pixel 组，pixel 数据将为空。")
            for key in pixel_keys:
                data["pixel"][key] = np.array([])

        # grains 数据
        grain_keys = [
            "grainId", "phi1", "Phi", "phi2", "GOS", "area",
            "eqDiameter", "aspectRatio", "shapeFactor",
            "numNeighbors", "numPixel", "centroidX", "centroidY"
        ]
        if "grains" in f:
            grains_grp = f["grains"]
            for key in grain_keys:
                if key in grains_grp:
                    data["grains"][key] = np.array(grains_grp[key]).ravel()
                else:
                    warnings.warn(f"HDF5 中缺失数据集 /grains/{key}，跳过该字段。")
                    data["grains"][key] = np.array([])
        else:
            warnings.warn("HDF5 中缺失 /grains 组，grains 数据将为空。")
            for key in grain_keys:
                data["grains"][key] = np.array([])

        # boundaries 数据
        boundary_keys = [
            "grainId1", "grainId2", "misorientationAngle",
            "length", "midPointX", "midPointY"
        ]
        if "boundaries" in f:
            boundaries_grp = f["boundaries"]
            for key in boundary_keys:
                if key in boundaries_grp:
                    data["boundaries"][key] = np.array(boundaries_grp[key]).ravel()
                else:
                    warnings.warn(f"HDF5 中缺失数据集 /boundaries/{key}，跳过该字段。")
                    data["boundaries"][key] = np.array([])
        else:
            warnings.warn("HDF5 中缺失 /boundaries 组，boundaries 数据将为空。")
            for key in boundary_keys:
                data["boundaries"][key] = np.array([])

        # 元数据
        meta = {}
        # 根属性
        for attr_name, attr_val in f.attrs.items():
            meta[attr_name] = str(attr_val)
        # /meta 组属性
        if "meta" in f:
            for attr_name, attr_val in f["meta"].attrs.items():
                meta[attr_name] = str(attr_val)
        data["meta"] = meta

    return data


def _compute_is_boundary(
    x: np.ndarray, y: np.ndarray, grain_id: np.ndarray
) -> np.ndarray:
    """基于正方形网格假设，计算每个像素的 is_boundary（0 或 1）。

    本算法仅适用于正方形网格。若输入为六边形网格，请先通过 MTEX gridify() 转换，
    或在调用方检测后跳过本函数（将 is_boundary 设为 0）。

    算法依赖 MTEX ``gridify`` 后的正方形网格假设，不处理六边形网格。
    使用 NumPy 向量化实现，禁止 Python 循环。

    步骤：
    1. 计算 x 与 y 方向的步长，取最小正值；若不等则以 x 为准并发出警告。
    2. 根据行列索引将 grain_id 映射到二维网格。
    3. 通过 4-邻域 roll 判断边界像素。
    4. 展平回像素顺序返回。
    """
    x_unique = np.unique(x)
    y_unique = np.unique(y)

    if len(x_unique) > 1:
        step_x = float(np.min(np.diff(x_unique)))
    else:
        step_x = 1.0
    # 消除浮点噪声：步长精度到小数点后6位已远超EBSD物理精度
    step_x = round(step_x, 6)

    if len(y_unique) > 1:
        step_y = float(np.min(np.diff(y_unique)))
    else:
        step_y = 1.0
    step_y = round(step_y, 6)

    step = step_x
    if not np.isclose(step_x, step_y, rtol=0.01, atol=1e-6):
        warnings.warn(
            f"x 方向步长 ({step_x}) 与 y 方向步长 ({step_y}) 不一致，"
            f"以 x 方向步长 ({step_x}) 为准。"
        )

    x0 = np.min(x)
    y0 = np.min(y)

    col = np.round((x - x0) / step).astype(np.int32)
    row = np.round((y - y0) / step).astype(np.int32)

    n_rows = int(np.max(row)) + 1
    n_cols = int(np.max(col)) + 1
    grid = np.full((n_rows, n_cols), -1, dtype=np.int32)
    grid[row, col] = grain_id

    up = np.roll(grid, 1, axis=0)
    down = np.roll(grid, -1, axis=0)
    left = np.roll(grid, 1, axis=1)
    right = np.roll(grid, -1, axis=1)

    is_boundary_grid = (grid != -1) & (
        (grid != up) | (grid != down) | (grid != left) | (grid != right)
    )
    is_boundary = is_boundary_grid[row, col].astype(np.int32)
    return is_boundary


def _compute_grid_cell(
    x: np.ndarray, y: np.ndarray, step: float, multiplier: float
) -> np.ndarray:
    """计算空间哈希 grid_cell。

    cell_size = step * multiplier
    grid_x = floor(x / cell_size)
    grid_y = floor(y / cell_size)
    返回格式为 "gx|gy" 的字符串数组。
    """
    cell_size = step * multiplier
    grid_x = np.floor(x / cell_size).astype(np.int32)
    grid_y = np.floor(y / cell_size).astype(np.int32)
    return np.char.add(np.char.add(grid_x.astype(str), '|'), grid_y.astype(str))


def _import_pixels(conn, data: dict, step: float, cell_size_multiplier: float, is_hex_grid: bool = False):
    """导入 ebsd_pixels 表。"""
    pixel = data["pixel"]
    n = len(pixel.get("x", []))
    if n == 0:
        warnings.warn("pixel 数据为空，跳过 ebsd_pixels 导入。")
        return

    grain_id = pixel.get("grainId", np.zeros(n, dtype=np.int32))
    if is_hex_grid:
        is_boundary = np.zeros(n, dtype=np.int32)
    else:
        is_boundary = _compute_is_boundary(
            pixel["x"], pixel["y"], grain_id
        )
    grid_cell = _compute_grid_cell(
        pixel["x"], pixel["y"], step, cell_size_multiplier
    )

    df = pd.DataFrame({
        "pixel_idx": np.arange(n, dtype=np.int32),
        "x": np.round(pixel.get("x", np.zeros(n)), 3),
        "y": np.round(pixel.get("y", np.zeros(n)), 3),
        "grain_id": grain_id,
        "phase": pixel.get("phase", np.zeros(n, dtype=np.int32)),
        "phi1": np.round(pixel.get("phi1", np.zeros(n)), 2),
        "Phi": np.round(pixel.get("Phi", np.zeros(n)), 2),
        "phi2": np.round(pixel.get("phi2", np.zeros(n)), 2),
        "mis2mean": np.round(pixel.get("mis2mean", np.zeros(n)), 2),
        "is_boundary": is_boundary,
        "grid_cell": grid_cell,
    })

    conn.register("temp_pixels", df)
    conn.execute("""
        INSERT INTO ebsd_pixels (
            pixel_idx, x, y, grain_id, phase, phi1, Phi, phi2, mis2mean, is_boundary, grid_cell
        ) SELECT * FROM temp_pixels
    """)
    conn.execute("DROP VIEW temp_pixels")


def _import_grains(conn, data: dict):
    """导入 ebsd_grains 表。"""
    grains = data["grains"]
    n = len(grains.get("grainId", []))
    if n == 0:
        warnings.warn("grains 数据为空，跳过 ebsd_grains 导入。")
        return

    df = pd.DataFrame({
        "grain_id": grains.get("grainId", np.zeros(n, dtype=np.int32)),
        "phi1": np.round(grains.get("phi1", np.zeros(n)), 2),
        "Phi": np.round(grains.get("Phi", np.zeros(n)), 2),
        "phi2": np.round(grains.get("phi2", np.zeros(n)), 2),
        "gos": np.round(grains.get("GOS", np.zeros(n)), 3),
        "area": np.round(grains.get("area", np.zeros(n)), 3),
        "eq_diameter": np.round(grains.get("eqDiameter", np.zeros(n)), 3),
        "aspect_ratio": np.round(grains.get("aspectRatio", np.zeros(n)), 3),
        "shape_factor": np.round(grains.get("shapeFactor", np.zeros(n)), 3),
        "num_neighbors": grains.get("numNeighbors", np.zeros(n, dtype=np.int32)),
        "num_pixel": grains.get("numPixel", np.zeros(n, dtype=np.int32)),
        "centroid_x": np.round(grains.get("centroidX", np.zeros(n)), 3),
        "centroid_y": np.round(grains.get("centroidY", np.zeros(n)), 3),
    })

    conn.register("temp_grains", df)
    conn.execute("""
        INSERT INTO ebsd_grains (
            grain_id, phi1, Phi, phi2, gos, area, eq_diameter, aspect_ratio,
            shape_factor, num_neighbors, num_pixel, centroid_x, centroid_y
        ) SELECT * FROM temp_grains
    """)
    conn.execute("DROP VIEW temp_grains")


def _import_boundaries(conn, data: dict):
    """导入 ebsd_boundaries 表。"""
    boundaries = data["boundaries"]
    n = len(boundaries.get("grainId1", []))
    if n == 0:
        warnings.warn("boundaries 数据为空，跳过 ebsd_boundaries 导入。")
        return

    length_arr = boundaries.get("length", np.zeros(n))
    if len(length_arr) == 1 and n > 1:
        length_arr = np.full(n, length_arr[0])

    df = pd.DataFrame({
        "boundary_id": np.arange(n, dtype=np.int32),
        "grain_id1": boundaries.get("grainId1", np.zeros(n, dtype=np.int32)),
        "grain_id2": boundaries.get("grainId2", np.zeros(n, dtype=np.int32)),
        "misorientation_angle": np.round(boundaries.get("misorientationAngle", np.zeros(n)), 2),
        "length": np.round(length_arr, 3),
        "mid_point_x": np.round(boundaries.get("midPointX", np.zeros(n)), 3),
        "mid_point_y": np.round(boundaries.get("midPointY", np.zeros(n)), 3),
    })

    conn.register("temp_boundaries", df)
    conn.execute("""
        INSERT INTO ebsd_boundaries (
            boundary_id, grain_id1, grain_id2, misorientation_angle, length, mid_point_x, mid_point_y
        ) SELECT * FROM temp_boundaries
    """)
    conn.execute("DROP VIEW temp_boundaries")


def _import_meta(conn, data: dict):
    """导入 ebsd_meta 表。"""
    meta = data.get("meta", {})
    if not meta:
        warnings.warn("元数据为空，跳过 ebsd_meta 导入。")
        return

    df = pd.DataFrame([
        {"key": str(k), "value": str(v)}
        for k, v in meta.items()
    ])

    conn.register("temp_meta", df)
    conn.execute("INSERT INTO ebsd_meta (key, value) SELECT key, value FROM temp_meta")
    conn.execute("DROP VIEW temp_meta")


def _create_indexes(conn):
    """创建 EBSD 相关索引。"""
    conn.execute("CREATE INDEX ebsd_idx_pixels_xy ON ebsd_pixels(x, y)")
    conn.execute("CREATE INDEX ebsd_idx_pixels_grain ON ebsd_pixels(grain_id)")
    conn.execute("CREATE INDEX ebsd_idx_pixels_grid ON ebsd_pixels(grid_cell)")
    conn.execute("CREATE INDEX ebsd_idx_boundaries_g1 ON ebsd_boundaries(grain_id1)")
    conn.execute("CREATE INDEX ebsd_idx_boundaries_g2 ON ebsd_boundaries(grain_id2)")
    conn.execute("CREATE INDEX ebsd_idx_boundaries_mid ON ebsd_boundaries(mid_point_x, mid_point_y)")
    conn.execute("CREATE INDEX ebsd_idx_pixels_relxy ON ebsd_pixels(rel_x, rel_y)")
    conn.execute("CREATE INDEX ebsd_idx_grains_relxy ON ebsd_grains(centroid_rel_x, centroid_rel_y)")
    conn.execute("CREATE INDEX ebsd_idx_boundaries_relxy ON ebsd_boundaries(mid_point_rel_x, mid_point_rel_y)")


def import_ebsd_to_duckdb(
    db_path: str, h5_path: str, cell_size_multiplier: float = 10.0
):
    """将 MTEX 处理后的 EBSD HDF5 数据导入到 DuckDB 数据库中。

    整个导入过程包裹在单个事务中，失败自动回滚。
    默认先删除旧 EBSD 表后重建，保证幂等性。
    缺失的 HDF5 路径通过 warnings.warn 提示并跳过，不中断整体导入。
    元数据属性缺失时写入空字符串，不报错。

    Parameters
    ----------
    db_path:
        目标 DuckDB 文件路径。
    h5_path:
        源 HDF5 文件路径。
    cell_size_multiplier:
        grid_cell 分桶尺寸相对于扫描步长的倍数，默认 10.0。
    """
    data = _read_hdf5_data(h5_path)

    # 计算步长用于后续 grid_cell 计算
    pixel = data["pixel"]
    if len(pixel.get("x", [])) > 1:
        x_unique = np.unique(pixel["x"])
        step = float(np.min(np.diff(x_unique))) if len(x_unique) > 1 else 1.0
        step = round(step, 6)
    else:
        step = 1.0

    # 检测网格类型：六边形网格的典型特征是 step_y / step_x ≈ sqrt(3)
    hex_ratio = np.sqrt(3)
    if len(pixel.get("x", [])) > 1 and len(pixel.get("y", [])) > 1:
        x_unique = np.unique(pixel["x"])
        y_unique = np.unique(pixel["y"])
        step_x = round(float(np.min(np.diff(x_unique))), 6) if len(x_unique) > 1 else 1.0
        step_y = round(float(np.min(np.diff(y_unique))), 6) if len(y_unique) > 1 else 1.0
        ratio = step_y / step_x if step_x > 0 else 1.0
        is_hex_grid = np.isclose(ratio, hex_ratio, atol=0.05)
    else:
        is_hex_grid = False

    if is_hex_grid:
        warnings.warn(
            "检测到六边形网格数据（step_y / step_x ≈ √3）。"
            "is_boundary 将设为 0，建议在 MATLAB 端使用 gridify() 转换为正方形网格后重新导出 HDF5。"
        )

    conn = duckdb.connect(db_path)
    try:
        conn.execute("BEGIN TRANSACTION")

        # 删除旧表（若存在）
        conn.execute("DROP TABLE IF EXISTS ebsd_pixels")
        conn.execute("DROP TABLE IF EXISTS ebsd_grains")
        conn.execute("DROP TABLE IF EXISTS ebsd_boundaries")
        conn.execute("DROP TABLE IF EXISTS ebsd_meta")

        # 建表
        conn.execute("""
            CREATE TABLE ebsd_pixels (
                pixel_idx INTEGER PRIMARY KEY,
                x DOUBLE,
                y DOUBLE,
                grain_id INTEGER,
                phase INTEGER,
                phi1 DOUBLE,
                Phi DOUBLE,
                phi2 DOUBLE,
                mis2mean DOUBLE,
                is_boundary INTEGER,
                rel_x DOUBLE,
                rel_y DOUBLE,
                grid_cell VARCHAR
            )
        """)
        conn.execute("""
            CREATE TABLE ebsd_grains (
                grain_id INTEGER PRIMARY KEY,
                phi1 DOUBLE,
                Phi DOUBLE,
                phi2 DOUBLE,
                gos DOUBLE,
                area DOUBLE,
                eq_diameter DOUBLE,
                aspect_ratio DOUBLE,
                shape_factor DOUBLE,
                num_neighbors INTEGER,
                num_pixel INTEGER,
                centroid_x DOUBLE,
                centroid_y DOUBLE,
                centroid_rel_x DOUBLE,
                centroid_rel_y DOUBLE
            )
        """)
        conn.execute("""
            CREATE TABLE ebsd_boundaries (
                boundary_id INTEGER PRIMARY KEY,
                grain_id1 INTEGER,
                grain_id2 INTEGER,
                misorientation_angle DOUBLE,
                length DOUBLE,
                mid_point_x DOUBLE,
                mid_point_y DOUBLE,
                mid_point_rel_x DOUBLE,
                mid_point_rel_y DOUBLE
            )
        """)
        conn.execute("""
            CREATE TABLE ebsd_meta (
                key VARCHAR PRIMARY KEY,
                value VARCHAR
            )
        """)

        # 导入数据
        _import_pixels(conn, data, step, cell_size_multiplier, is_hex_grid)
        _import_grains(conn, data)
        _import_boundaries(conn, data)
        _import_meta(conn, data)

        # 创建索引
        _create_indexes(conn)

        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def main():
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="将 MTEX 处理后的 EBSD HDF5 数据导入 DuckDB 数据库。",
        epilog="示例: python ebsd_importer.py --sample UFH1 --cell-size-multiplier 10.0"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="目标数据库路径。默认通过 --sample 推断为 ../data/database/{sample}.db（小写）。"
    )
    parser.add_argument(
        "--h5-path",
        type=str,
        default=None,
        help="源 HDF5 路径。默认通过 --sample 推断为 ../data/EBSD/{sample}.h5。"
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="样品名。默认读取 config_loader.get_active_sample_name()。"
    )
    parser.add_argument(
        "--cell-size-multiplier",
        type=float,
        default=10.0,
        help="grid_cell 分桶倍数，默认 10.0。"
    )

    args = parser.parse_args()

    # 本地导入避免循环依赖
    from config_loader import get_active_sample_name

    sample = args.sample
    if sample is None:
        sample = get_active_sample_name()

    db_path = args.db_path
    if db_path is None:
        db_path = os.path.join("..", "data", "database", f"{sample.lower()}.db")

    h5_path = args.h5_path
    if h5_path is None:
        h5_path = os.path.join("..", "data", "EBSD", f"{sample}.h5")

    import_ebsd_to_duckdb(db_path, h5_path, args.cell_size_multiplier)


if __name__ == "__main__":
    main()

"""热图生成工具（纯 NumPy / SciPy 实现，不依赖 Qt）。

提供散点数据插值到规则网格以及 convex hull 掩码生成等功能，
用于在 Matplotlib 画布上叠加 EDS 元素热图。
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull, Delaunay


def get_convex_hull_mask(
    points: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    max_hull_points: int = 10000,
) -> np.ndarray:
    """生成 convex hull 内部掩码：仅 hull 内部的网格点标记为 True。

    若原始点数量超过 ``max_hull_points``，则均匀子采样以避免 QHull 性能爆炸。

    Parameters
    ----------
    points:
        原始散点坐标，形状 ``(n, 2)``。
    grid_x, grid_y:
        二维网格坐标（例如 ``np.meshgrid`` 的输出）。
    max_hull_points:
        参与 ``ConvexHull`` 计算的最大点数；超出则均匀子采样。

    Returns
    -------
    np.ndarray
        与 ``grid_x`` 同形状的布尔数组。
    """
    if len(points) < 3:
        # 少于 3 个点时 convex hull 无定义，全部视为内部
        return np.ones(grid_x.shape, dtype=bool)

    # 若点数过多则子采样，避免 QHull 性能爆炸
    if len(points) > max_hull_points:
        step = max(1, len(points) // max_hull_points)
        sampled = points[::step]
    else:
        sampled = points

    hull = ConvexHull(sampled)
    # 基于 hull 顶点构建 Delaunay 三角剖分，用于快速判断点是否在 hull 内部
    delaunay = Delaunay(sampled[hull.vertices])

    # 将网格点展平为 (N, 2) 数组进行批量判断
    flat_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    mask = delaunay.find_simplex(flat_points) >= 0
    return mask.reshape(grid_x.shape)


def generate_heatmap_data(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    resolution: int = 200,
    method: str = "linear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """将散点数据插值到规则网格，并在 convex hull 外部掩码为 NaN。

    Parameters
    ----------
    x, y, values:
        等长的一维数组，分别表示横坐标、纵坐标及对应数值。
    resolution:
        较长轴上的网格单元数。
    method:
        传递给 ``scipy.interpolate.griddata`` 的插值方法。

    Returns
    -------
    grid_x, grid_y, grid_z, actual_method:
        二维网格数组。hull 外部单元格为 ``np.nan``。
        ``actual_method`` 为实际使用的插值方法（大数据集时可能自动降级）。
    """
    points = np.column_stack((x, y))

    # 根据较长轴确定均匀的网格分辨率
    x_range = x.max() - x.min()
    y_range = y.max() - y.min()

    if x_range <= 0 or y_range <= 0:
        raise ValueError("x and y must span a non-zero range")

    ratio = x_range / y_range if y_range > 0 else 1.0
    if ratio >= 1.0:
        nx = resolution
        ny = max(2, int(resolution / ratio))
    else:
        ny = resolution
        nx = max(2, int(resolution * ratio))

    xi = np.linspace(x.min(), x.max(), nx)
    yi = np.linspace(y.min(), y.max(), ny)
    grid_x, grid_y = np.meshgrid(xi, yi)

    # 自动保护：大数据集强制使用 nearest 插值，避免 Delaunay 三角剖分爆炸
    actual_method = method
    if len(x) > 50000 and method != "nearest":
        import logging
        logging.warning(
            f"Data points ({len(x)}) exceed threshold; forcing method='nearest'."
        )
        actual_method = "nearest"

    # 执行插值
    grid_z = griddata(points, values, (grid_x, grid_y), method=actual_method)
    if grid_z is None:
        grid_z = np.full(grid_x.shape, np.nan)

    # 在 convex hull 外部掩码为 NaN
    mask = get_convex_hull_mask(points, grid_x, grid_y)
    grid_z = np.where(mask, grid_z, np.nan)

    return grid_x, grid_y, grid_z, actual_method

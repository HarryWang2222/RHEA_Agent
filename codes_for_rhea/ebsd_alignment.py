"""
ebsd_alignment.py
==================
EBSD 数据相对坐标系对齐模块。

功能：
- 基于手动参考点拟合 EBSD 相对坐标系（origin, vx, vy）
- 将 EBSD 像素/晶粒/晶界的物理坐标批量转换为相对坐标并存入 DuckDB
- 自研立方晶系 IPF（反极图）颜色映射
- 可视化验证：左右对照图（原始物理坐标 vs 相对坐标）

主要函数：
- fit_ebsd_coordinate_system: 基于参考点拟合坐标系
- convert_ebsd_pixels_to_relative: 转换像素坐标
- convert_ebsd_grains_to_relative: 转换晶粒质心坐标
- convert_ebsd_boundaries_to_relative: 转换晶界中点坐标
- align_ebsd_sample: 一键对齐入口
- compute_ipf_colors: IPF 颜色映射
- plot_ebsd_alignment_check: 可视化验证
"""

import os
import argparse
import itertools
import numpy as np
import duckdb
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. 坐标系拟合
# ---------------------------------------------------------------------------

def fit_ebsd_coordinate_system(x_axis_points, y_axis_points, reverse_x=False, reverse_y=False):
    """
    基于参考点拟合 EBSD 相对坐标系。

    对 X 轴和 Y 轴上的参考点分别做 PCA，取第一主成分作为方向向量；
    用两条拟合直线的最近交点作为原点。

    Parameters
    ----------
    x_axis_points : array_like, shape (N, 2)
        X 轴参考点坐标（物理坐标，μm）。
    y_axis_points : array_like, shape (M, 2)
        Y 轴参考点坐标（物理坐标，μm）。
    reverse_x : bool, optional
        是否翻转 X 轴方向，默认 False。
    reverse_y : bool, optional
        是否翻转 Y 轴方向，默认 False。

    Returns
    -------
    origin : np.ndarray, shape (2,)
        拟合出的原点坐标。
    vx : np.ndarray, shape (2,)
        X 轴单位方向向量。
    vy : np.ndarray, shape (2,)
        Y 轴单位方向向量。
    """
    x_axis_points = np.asarray(x_axis_points, dtype=float)
    y_axis_points = np.asarray(y_axis_points, dtype=float)

    if x_axis_points.ndim != 2 or x_axis_points.shape[1] != 2:
        raise ValueError("x_axis_points 必须是形状为 (N, 2) 的数组")
    if y_axis_points.ndim != 2 or y_axis_points.shape[1] != 2:
        raise ValueError("y_axis_points 必须是形状为 (M, 2) 的数组")

    def _fit_direction(points):
        """对点集做 PCA，返回第一主成分（单位向量），方向与首尾点一致。"""
        pts = np.asarray(points, dtype=float)
        mean = np.mean(pts, axis=0)
        centered = pts - mean
        # SVD：第一右奇异向量即第一主成分方向
        _, s, vh = np.linalg.svd(centered, full_matrices=False)
        if len(s) == 0 or s[0] == 0:
            raise ValueError("参考点分布退化，无法拟合方向向量")
        direction = vh[0, :].copy()
        # 使方向与首尾点方向一致
        overall = pts[-1] - pts[0]
        if np.dot(direction, overall) < 0:
            direction = -direction
        return direction / np.linalg.norm(direction)

    vx = _fit_direction(x_axis_points)
    vy = _fit_direction(y_axis_points)

    # 最小二乘求两直线最近交点作为原点
    p1 = np.mean(x_axis_points, axis=0)
    p2 = np.mean(y_axis_points, axis=0)
    A = np.column_stack([vx, -vy])
    b = p2 - p1
    t = np.linalg.lstsq(A, b, rcond=None)[0]
    origin = p1 + t[0] * vx

    # 根据配置翻转方向
    if reverse_x:
        vx = -vx
    if reverse_y:
        vy = -vy

    return origin, vx, vy


# ---------------------------------------------------------------------------
# 2. 坐标转换（DuckDB SQL 批量计算）
# ---------------------------------------------------------------------------

def convert_ebsd_pixels_to_relative(db_path, origin, vx, vy, decimal_places=1):
    """
    将 ebsd_pixels 表的物理坐标 (x, y) 转换为相对坐标 (rel_x, rel_y)。

    通过 DuckDB SQL 的标量表达式完成批量更新：
    rel_x = ((x - ox) * vx[0] + (y - oy) * vx[1])
    rel_y = ((x - ox) * vy[0] + (y - oy) * vy[1])

    Parameters
    ----------
    db_path : str
        DuckDB 数据库文件路径。
    origin : np.ndarray, shape (2,)
        原点坐标 [ox, oy]。
    vx : np.ndarray, shape (2,)
        X 轴单位方向向量。
    vy : np.ndarray, shape (2,)
        Y 轴单位方向向量。
    decimal_places : int, optional
        相对坐标保留小数位数，默认 1。
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    ox, oy = float(origin[0]), float(origin[1])
    vxx, vxy = float(vx[0]), float(vx[1])
    vyx, vyy = float(vy[0]), float(vy[1])

    conn = duckdb.connect(db_path)
    try:
        col_info = conn.execute("PRAGMA table_info(ebsd_pixels)").fetchall()
        col_names = {row[1] for row in col_info}

        if "rel_x" not in col_names:
            conn.execute("ALTER TABLE ebsd_pixels ADD COLUMN rel_x DOUBLE")
        if "rel_y" not in col_names:
            conn.execute("ALTER TABLE ebsd_pixels ADD COLUMN rel_y DOUBLE")

        dp = int(decimal_places)
        conn.execute(f"""
            UPDATE ebsd_pixels
            SET rel_x = ROUND(((x - {ox}) * {vxx} + (y - {oy}) * {vxy}), {dp}),
                rel_y = ROUND(((x - {ox}) * {vyx} + (y - {oy}) * {vyy}), {dp})
        """)
    except Exception as e:
        print(f"更新 ebsd_pixels 相对坐标失败: {e}")
        raise
    finally:
        conn.close()


def convert_ebsd_grains_to_relative(db_path, origin, vx, vy, decimal_places=1):
    """
    将 ebsd_grains 表的质心坐标 (centroid_x, centroid_y) 转换为相对坐标
    (centroid_rel_x, centroid_rel_y)。

    Parameters
    ----------
    db_path : str
        DuckDB 数据库文件路径。
    origin : np.ndarray, shape (2,)
        原点坐标 [ox, oy]。
    vx : np.ndarray, shape (2,)
        X 轴单位方向向量。
    vy : np.ndarray, shape (2,)
        Y 轴单位方向向量。
    decimal_places : int, optional
        相对坐标保留小数位数，默认 1。
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    ox, oy = float(origin[0]), float(origin[1])
    vxx, vxy = float(vx[0]), float(vx[1])
    vyx, vyy = float(vy[0]), float(vy[1])

    conn = duckdb.connect(db_path)
    try:
        col_info = conn.execute("PRAGMA table_info(ebsd_grains)").fetchall()
        col_names = {row[1] for row in col_info}

        if "centroid_rel_x" not in col_names:
            conn.execute("ALTER TABLE ebsd_grains ADD COLUMN centroid_rel_x DOUBLE")
        if "centroid_rel_y" not in col_names:
            conn.execute("ALTER TABLE ebsd_grains ADD COLUMN centroid_rel_y DOUBLE")

        dp = int(decimal_places)
        conn.execute(f"""
            UPDATE ebsd_grains
            SET centroid_rel_x = ROUND(((centroid_x - {ox}) * {vxx} + (centroid_y - {oy}) * {vxy}), {dp}),
                centroid_rel_y = ROUND(((centroid_x - {ox}) * {vyx} + (centroid_y - {oy}) * {vyy}), {dp})
        """)
    except Exception as e:
        print(f"更新 ebsd_grains 相对坐标失败: {e}")
        raise
    finally:
        conn.close()


def convert_ebsd_boundaries_to_relative(db_path, origin, vx, vy, decimal_places=1):
    """
    将 ebsd_boundaries 表的中点坐标 (mid_point_x, mid_point_y) 转换为相对坐标
    (mid_point_rel_x, mid_point_rel_y)。

    Parameters
    ----------
    db_path : str
        DuckDB 数据库文件路径。
    origin : np.ndarray, shape (2,)
        原点坐标 [ox, oy]。
    vx : np.ndarray, shape (2,)
        X 轴单位方向向量。
    vy : np.ndarray, shape (2,)
        Y 轴单位方向向量。
    decimal_places : int, optional
        相对坐标保留小数位数，默认 1。
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    ox, oy = float(origin[0]), float(origin[1])
    vxx, vxy = float(vx[0]), float(vx[1])
    vyx, vyy = float(vy[0]), float(vy[1])

    conn = duckdb.connect(db_path)
    try:
        col_info = conn.execute("PRAGMA table_info(ebsd_boundaries)").fetchall()
        col_names = {row[1] for row in col_info}

        if "mid_point_rel_x" not in col_names:
            conn.execute("ALTER TABLE ebsd_boundaries ADD COLUMN mid_point_rel_x DOUBLE")
        if "mid_point_rel_y" not in col_names:
            conn.execute("ALTER TABLE ebsd_boundaries ADD COLUMN mid_point_rel_y DOUBLE")

        dp = int(decimal_places)
        conn.execute(f"""
            UPDATE ebsd_boundaries
            SET mid_point_rel_x = ROUND(((mid_point_x - {ox}) * {vxx} + (mid_point_y - {oy}) * {vxy}), {dp}),
                mid_point_rel_y = ROUND(((mid_point_x - {ox}) * {vyx} + (mid_point_y - {oy}) * {vyy}), {dp})
        """)
    except Exception as e:
        print(f"更新 ebsd_boundaries 相对坐标失败: {e}")
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. 一键对齐入口
# ---------------------------------------------------------------------------

def align_ebsd_sample(db_path, sample_name=None, plot=True):
    """
    一键对齐 EBSD 数据到相对坐标系。

    流程：
    1. 读取配置获取参考点与翻转标志；
    2. 拟合坐标系（origin, vx, vy）；
    3. 批量转换三张表的坐标；
    4. 创建/确认相对坐标索引；
    5. 可选生成可视化对照图。

    Parameters
    ----------
    db_path : str
        DuckDB 数据库文件路径。
    sample_name : str, optional
        样品名。若为 None，则调用 config_loader.get_active_sample_name() 获取。
    plot : bool, optional
        是否生成可视化验证图，默认 True。

    Returns
    -------
    tuple
        (origin, vx, vy) 拟合出的坐标系参数。
    """
    from config_loader import get_active_sample_name, get_alignment_config

    if sample_name is None:
        sample_name = get_active_sample_name()

    cfg = get_alignment_config("ebsd", sample_name)
    x_axis_points = cfg.get("x_axis_points", [])
    y_axis_points = cfg.get("y_axis_points", [])
    reverse_x = cfg.get("reverse_x", False)
    reverse_y = cfg.get("reverse_y", False)

    if not x_axis_points or not y_axis_points:
        raise ValueError(
            f"样品 '{sample_name}' 的 EBSD 对齐参考点未配置。"
            f"请在 config.json 的 ebsd_alignment 中设置 x_axis_points 和 y_axis_points。"
        )

    origin, vx, vy = fit_ebsd_coordinate_system(
        x_axis_points, y_axis_points, reverse_x=reverse_x, reverse_y=reverse_y
    )

    convert_ebsd_pixels_to_relative(db_path, origin, vx, vy)
    convert_ebsd_grains_to_relative(db_path, origin, vx, vy)
    convert_ebsd_boundaries_to_relative(db_path, origin, vx, vy)

    # 创建/确认相对坐标索引
    conn = duckdb.connect(db_path)
    try:
        indexes = conn.execute(
            "SELECT index_name FROM duckdb_indexes() WHERE table_name IN "
            "('ebsd_pixels', 'ebsd_grains', 'ebsd_boundaries')"
        ).fetchall()
        index_names = {row[0] for row in indexes}

        if "ebsd_idx_pixels_relxy" not in index_names:
            conn.execute("CREATE INDEX ebsd_idx_pixels_relxy ON ebsd_pixels(rel_x, rel_y)")
        if "ebsd_idx_grains_relxy" not in index_names:
            conn.execute("CREATE INDEX ebsd_idx_grains_relxy ON ebsd_grains(centroid_rel_x, centroid_rel_y)")
        if "ebsd_idx_boundaries_relxy" not in index_names:
            conn.execute(
                "CREATE INDEX ebsd_idx_boundaries_relxy ON ebsd_boundaries(mid_point_rel_x, mid_point_rel_y)"
            )
    except Exception as e:
        print(f"创建相对坐标索引失败: {e}")
        raise
    finally:
        conn.close()

    if plot:
        plot_ebsd_alignment_check(
            db_path, x_axis_points, y_axis_points, origin, vx, vy, sample_name
        )

    print(f"EBSD 对齐完成 - 样品: {sample_name}")
    print(f"  Origin: ({origin[0]:.3f}, {origin[1]:.3f})")
    print(f"  Vx    : ({vx[0]:.6f}, {vx[1]:.6f})")
    print(f"  Vy    : ({vy[0]:.6f}, {vy[1]:.6f})")

    return origin, vx, vy


# ---------------------------------------------------------------------------
# 4. IPF 颜色映射（自研核心算法）
# ---------------------------------------------------------------------------

def _bunge_to_rotation_matrix(phi1, Phi, phi2):
    """
    将 Bunge 欧拉角（度）转换为方向余弦矩阵 g（样品→晶体）。

    Parameters
    ----------
    phi1, Phi, phi2 : float or np.ndarray
        Bunge 欧拉角，单位为度。可以是标量或数组。

    Returns
    -------
    g : np.ndarray
        方向余弦矩阵，shape 为 (..., 3, 3)。
        g 的约定：将样品坐标系中的向量变换到晶体坐标系，
        即 v_crystal = g @ v_sample。
    """
    p1 = np.deg2rad(phi1)
    P = np.deg2rad(Phi)
    p2 = np.deg2rad(phi2)

    c1, s1 = np.cos(p1), np.sin(p1)
    cP, sP = np.cos(P), np.sin(P)
    c2, s2 = np.cos(p2), np.sin(p2)

    # Bunge 约定下的方向余弦矩阵（样品→晶体）
    g = np.empty(np.broadcast(p1, P, p2).shape + (3, 3))

    g[..., 0, 0] = c1 * c2 - s1 * s2 * cP
    g[..., 0, 1] = s1 * c2 + c1 * s2 * cP
    g[..., 0, 2] = s2 * sP

    g[..., 1, 0] = -c1 * s2 - s1 * c2 * cP
    g[..., 1, 1] = -s1 * s2 + c1 * c2 * cP
    g[..., 1, 2] = c2 * sP

    g[..., 2, 0] = s1 * sP
    g[..., 2, 1] = -c1 * sP
    g[..., 2, 2] = cP

    return g


_CUBIC_SYMMETRY_OPS = None


def _cubic_symmetry_operations():
    """
    返回立方晶系 m-3m 的 24 个旋转对称操作矩阵。
    结果会被缓存，避免重复计算。
    """
    global _CUBIC_SYMMETRY_OPS
    if _CUBIC_SYMMETRY_OPS is not None:
        return _CUBIC_SYMMETRY_OPS

    ops = []
    for perm in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([-1, 1], repeat=3):
            mat = np.zeros((3, 3), dtype=float)
            for i, (j, s) in enumerate(zip(perm, signs)):
                mat[i, j] = float(s)
            if np.isclose(np.linalg.det(mat), 1.0):
                ops.append(mat)
    _CUBIC_SYMMETRY_OPS = np.array(ops, dtype=float)
    return _CUBIC_SYMMETRY_OPS


def _map_to_fundamental_sector(directions):
    """
    将晶体方向数组映射到标准反极图三角形。

    标准三角形定义：立方晶系第一卦限内满足 z >= y >= x >= 0 的区域。

    Parameters
    ----------
    directions : np.ndarray, shape (N, 3)
        晶体方向数组（已归一化）。

    Returns
    -------
    fundamental_dirs : np.ndarray, shape (N, 3)
        映射到标准三角形后的方向数组，满足 z >= y >= x >= 0。
    """
    dirs = np.asarray(directions, dtype=float)
    ops = _cubic_symmetry_operations()  # (24, 3, 3)

    # 对所有方向应用 24 个对称操作：(N, 24, 3)
    transformed = np.einsum("rij,nj->nri", ops, dirs)
    abs_transformed = np.abs(transformed)

    # 对每个对称结果按分量排序，得到 [x, y, z] 满足 x <= y <= z
    sorted_abs = np.sort(abs_transformed, axis=2)  # (N, 24, 3)

    # 所有 24 个结果排序后都满足条件，取每个像素的第一个即可
    fundamental_dirs = sorted_abs[:, 0, :].copy()

    # 归一化到单位长度
    norms = np.linalg.norm(fundamental_dirs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    fundamental_dirs = fundamental_dirs / norms

    return fundamental_dirs


def _fundamental_to_rgb(fundamental_dirs):
    """
    将标准三角形内的方向转换为 RGB 颜色。

    基于到三边的距离（重心坐标）进行着色：
    - 三角形顶点 A=[0,0,1] (001) → 红色
    - 三角形顶点 B=[0,1,1]/√2 (011) → 绿色
    - 三角形顶点 C=[1,1,1]/√3 (111) → 蓝色

    对于标准三角形内满足 z >= y >= x >= 0 的点 P=[x, y, z]：
    - 到 BC 边（y=z 平面）的距离 ∝ z - y  → 红色分量
    - 到 CA 边（x=y 平面）的距离 ∝ y - x  → 绿色分量
    - 到 AB 边（x=0 平面）的距离 ∝ x      → 蓝色分量

    归一化后 RGB = [(z-y)/z, (y-x)/z, x/z]，分量之和为 1。

    Parameters
    ----------
    fundamental_dirs : np.ndarray, shape (N, 3)
        标准三角形内的方向数组，已归一化，满足 z >= y >= x >= 0。

    Returns
    -------
    rgb : np.ndarray, shape (N, 3)
        RGB 颜色数组，值域 [0, 1]。
    """
    dirs = np.asarray(fundamental_dirs, dtype=float)
    x = dirs[:, 0]
    y = dirs[:, 1]
    z = dirs[:, 2]

    # 避免除以零
    z_safe = np.where(z < 1e-12, 1e-12, z)

    r = (z - y) / z_safe
    g = (y - x) / z_safe
    b = x / z_safe

    rgb = np.column_stack([r, g, b])
    # 裁剪到 [0, 1]
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


def compute_ipf_colors(phi1, Phi, phi2, reference_direction=None):
    """
    计算立方晶系反极图（IPF）颜色。

    Parameters
    ----------
    phi1, Phi, phi2 : np.ndarray
        Bunge 欧拉角数组，单位为度。
    reference_direction : array_like, optional
        样品坐标系中的参考方向，默认 [0, 0, 1]（即法向 ND）。

    Returns
    -------
    rgb : np.ndarray, shape (N, 3)
        RGB 颜色数组，值域 [0, 1]。

    Notes
    -----
    方向余弦矩阵 g 的约定为"样品→晶体"，即 v_crystal = g @ v_sample。
    若实际颜色与预期不符，可尝试改用 g^T @ reference_direction。
    """
    if reference_direction is None:
        reference_direction = np.array([0.0, 0.0, 1.0])
    else:
        reference_direction = np.asarray(reference_direction, dtype=float)
        reference_direction = reference_direction / np.linalg.norm(reference_direction)

    # 计算旋转矩阵 g（样品→晶体）
    g = _bunge_to_rotation_matrix(phi1, Phi, phi2)

    # 将样品参考方向转换到晶体坐标系：v_crystal = g @ v_sample
    # g shape: (..., 3, 3), reference_direction shape: (3,)
    crystal_dirs = np.einsum("...ij,j->...i", g, reference_direction)

    # 展平为 (N, 3) 以进行映射
    original_shape = crystal_dirs.shape[:-1]
    flat_dirs = crystal_dirs.reshape(-1, 3)

    # 映射到标准三角形
    fundamental_dirs = _map_to_fundamental_sector(flat_dirs)

    # 重心坐标 → RGB
    rgb = _fundamental_to_rgb(fundamental_dirs)

    # 恢复原始形状
    rgb = rgb.reshape(original_shape + (3,))
    return rgb


# ---------------------------------------------------------------------------
# 5. 可视化
# ---------------------------------------------------------------------------

def _build_rgb_image_from_pixels(db_path):
    """
    从 ebsd_pixels 表构建 IPF 彩色图像。

    Parameters
    ----------
    db_path : str
        DuckDB 数据库文件路径。

    Returns
    -------
    rgb_image : np.ndarray, shape (rows, cols, 3)
        RGB 图像数组，值域 [0, 1]。
    extent : tuple
        (x_min, x_max, y_max, y_min)，用于 imshow 的 extent 参数。
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    conn = duckdb.connect(db_path)
    try:
        # 不需要 ORDER BY，直接用坐标映射到网格位置
        df = conn.execute("""
            SELECT x, y, phi1, Phi, phi2
            FROM ebsd_pixels
        """).df()
    finally:
        conn.close()

    if df.empty:
        raise ValueError("ebsd_pixels 表为空，无法构建图像")

    x = df["x"].values
    y = df["y"].values
    phi1 = df["phi1"].values
    Phi = df["Phi"].values
    phi2 = df["phi2"].values

    # 计算唯一值数量确定网格尺寸
    x_unique = np.unique(x)
    y_unique = np.unique(y)
    n_cols = len(x_unique)
    n_rows = len(y_unique)

    # 计算 IPF 颜色
    rgb = compute_ipf_colors(phi1, Phi, phi2)

    # 创建全灰色背景图像（缺失像素显示为灰色）
    rgb_image = np.full((n_rows, n_cols, 3), 0.5, dtype=np.float32)

    # 向量化映射：将每个像素按坐标放置到网格中
    x_idx = np.searchsorted(x_unique, x)
    y_idx = np.searchsorted(y_unique, y)
    rgb_image[y_idx, x_idx] = rgb

    x_min, x_max = float(x_unique[0]), float(x_unique[-1])
    y_min, y_max = float(y_unique[0]), float(y_unique[-1])
    extent = (x_min, x_max, y_max, y_min)

    return rgb_image, extent


def _draw_axis_arrows(ax, origin, vx, vy, scale, color_x="green", color_y="purple",
                       linewidth=1.5, head_width=None, head_length=None):
    """
    在坐标系原点处绘制带箭头的坐标轴方向。

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        目标坐标轴。
    origin : np.ndarray, shape (2,)
        箭头起点（物理坐标）。
    vx, vy : np.ndarray, shape (2,)
        X/Y 轴单位方向向量。
    scale : float
        箭头长度。
    color_x, color_y : str
        X/Y 轴箭头颜色。
    """
    ox, oy = origin

    # 垂直偏移，避免与原点标记重叠
    offset = scale * 0.15
    vx_perp = np.array([-vy[1], vy[0]])
    vy_perp = np.array([-vx[1], vx[0]])
    # 归一化偏移向量
    norm_vx_perp = np.linalg.norm(vx_perp)
    norm_vy_perp = np.linalg.norm(vy_perp)
    if norm_vx_perp > 0:
        vx_perp = vx_perp / norm_vx_perp * offset
    if norm_vy_perp > 0:
        vy_perp = vy_perp / norm_vy_perp * offset

    start_x = ox + vx_perp[0]
    start_y = oy + vx_perp[1]
    start_y_x = ox + vy_perp[0]
    start_y_y = oy + vy_perp[1]

    hw = scale * 0.08 if head_width is None else head_width
    hl = scale * 0.1 if head_length is None else head_length

    ax.arrow(
        start_x, start_y,
        vx[0] * scale, vx[1] * scale,
        color=color_x, width=linewidth, head_width=hw, head_length=hl,
        length_includes_head=True, zorder=5
    )
    ax.arrow(
        start_y_x, start_y_y,
        vy[0] * scale, vy[1] * scale,
        color=color_y, width=linewidth, head_width=hw, head_length=hl,
        length_includes_head=True, zorder=5
    )

    # 标注 X+, Y+
    ax.text(
        start_x + vx[0] * scale * 1.2,
        start_y + vx[1] * scale * 1.2,
        "X+", color=color_x, fontsize=12, fontweight="bold", zorder=6
    )
    ax.text(
        start_y_x + vy[0] * scale * 1.2,
        start_y_y + vy[1] * scale * 1.2,
        "Y+", color=color_y, fontsize=12, fontweight="bold", zorder=6
    )


def plot_ebsd_alignment_check(db_path, x_axis_points, y_axis_points, origin, vx, vy, sample_name):
    """
    生成 EBSD 对齐验证的左右对照图。

    左图显示原始物理坐标系下的 IPF 图，叠加参考点、原点和坐标轴；
    右图显示相对坐标系下的 IPF 图，叠加原点和坐标轴。

    Parameters
    ----------
    db_path : str
        DuckDB 数据库文件路径。
    x_axis_points : array_like, shape (N, 2)
        X 轴参考点。
    y_axis_points : array_like, shape (M, 2)
        Y 轴参考点。
    origin : np.ndarray, shape (2,)
        拟合原点。
    vx, vy : np.ndarray, shape (2,)
        X/Y 轴单位方向向量。
    sample_name : str
        样品名称，用于图片标题和文件名。
    """
    rgb_image, extent_phys = _build_rgb_image_from_pixels(db_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # ---------- 左图：原始物理坐标 ----------
    ax1.imshow(rgb_image, extent=extent_phys, aspect="equal", origin="upper")
    ax1.set_xlabel("X (μm)")
    ax1.set_ylabel("Y (μm)")
    ax1.set_title("EBSD IPF Map (Physical Coordinates)")

    xap = np.asarray(x_axis_points)
    yap = np.asarray(y_axis_points)

    # 参考点：红 X（X轴），蓝 X（Y轴）
    ax1.scatter(xap[:, 0], xap[:, 1], c="red", marker="x", s=80, label="X-axis ref", zorder=4)
    ax1.scatter(yap[:, 0], yap[:, 1], c="blue", marker="x", s=80, label="Y-axis ref", zorder=4)
    # 原点
    ax1.scatter(origin[0], origin[1], c="green", marker="x", s=150, linewidths=2, label="Origin", zorder=4)

    # 箭头 scale：取物理坐标 X 轴范围的 8%
    x_min_phys, x_max_phys = extent_phys[0], extent_phys[1]
    arrow_scale = (x_max_phys - x_min_phys) * 0.08
    _draw_axis_arrows(ax1, origin, vx, vy, arrow_scale)

    ax1.legend(loc="upper right")

    # ---------- 右图：相对坐标 ----------
    # 从数据库读取每个像素的相对坐标和欧拉角，用 scatter 精确绘制
    conn = duckdb.connect(db_path)
    try:
        df_rel = conn.execute("""
            SELECT rel_x, rel_y, phi1, Phi, phi2
            FROM ebsd_pixels
            WHERE rel_x IS NOT NULL AND rel_y IS NOT NULL
        """).df()
    finally:
        conn.close()

    if df_rel.empty:
        raise ValueError("ebsd_pixels 中 rel_x/rel_y 为空，无法绘制相对坐标图")

    rel_x_vals = df_rel["rel_x"].values
    rel_y_vals = df_rel["rel_y"].values
    rgb_rel = compute_ipf_colors(
        df_rel["phi1"].values,
        df_rel["Phi"].values,
        df_rel["phi2"].values
    )

    # scatter 绘制：markersize 很小，视觉上接近连续图像
    ax2.scatter(rel_x_vals, rel_y_vals, c=rgb_rel, s=1, marker="s", edgecolors="none")
    ax2.set_aspect("equal")
    ax2.set_xlabel("RelX (μm)")
    ax2.set_ylabel("RelY (μm)")
    ax2.set_title("EBSD IPF Map (Relative Coordinates)")

    # 原点 (0, 0)
    ax2.scatter(0, 0, c="green", marker="x", s=150, linewidths=2, label="Origin (0,0)", zorder=4)

    # 使用实际的 vx/vy 方向绘制箭头（在相对坐标系中 vx/vy 就是标准基方向）
    rel_x_range = float(np.ptp(rel_x_vals)) if len(rel_x_vals) > 1 else 1.0
    rel_y_range = float(np.ptp(rel_y_vals)) if len(rel_y_vals) > 1 else 1.0
    arrow_scale_rel = min(rel_x_range, rel_y_range) * 0.08
    _draw_axis_arrows(ax2, np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), arrow_scale_rel)

    ax2.legend(loc="upper right")

    fig.suptitle(f"EBSD Alignment Check - {sample_name}", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 保存图片
    output_dir = os.path.join("..", "output", "figure")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"EBSD_alignment_{sample_name}.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"对齐验证图已保存: {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. 命令行入口
# ---------------------------------------------------------------------------

def main():
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="将 EBSD 数据对齐到相对坐标系，并生成 IPF 可视化验证图。",
        epilog="示例: python ebsd_alignment.py --sample UFH1 --plot"
    )
    parser.add_argument("--db-path", type=str, default=None,
                        help="目标数据库路径。默认通过 --sample 推断为 ../data/database/{sample}.db（小写）。")
    parser.add_argument("--sample", type=str, default=None,
                        help="样品名。默认读取 config_loader.get_active_sample_name()。")
    parser.add_argument("--plot", action="store_true", default=True,
                        help="生成可视化验证图（默认开启）。")
    parser.add_argument("--no-plot", dest="plot", action="store_false",
                        help="禁止生成可视化验证图。")
    args = parser.parse_args()

    sample = args.sample
    if sample is None:
        from config_loader import get_active_sample_name
        sample = get_active_sample_name()

    db_path = args.db_path
    if db_path is None:
        db_path = os.path.join("..", "data", "database", f"{sample.lower()}.db")

    align_ebsd_sample(db_path, sample_name=sample, plot=args.plot)


if __name__ == "__main__":
    main()

"""
EDS_processing.py
=================
EDS（能谱分析）数据处理模块。

功能：
- 读取单元素或多元素的 EDS CSV 数据矩阵
- 根据扫描场宽构建物理坐标网格
- 基于参考点拟合 EDS 相对坐标系
- 将元素矩阵转换为散点格式的相对坐标 DataFrame
- 使用 KDTree 缓存与 KNN 加权匹配，将 EDS 元素含量对齐到 NanoInd 压痕点
- 提供多种可视化函数（元素分布图、多标签热图等）

主要函数：
- read_single_eds_csv_simple / read_eds_folder_simple: EDS 数据读取
- build_eds_physical_grid: 构建物理坐标网格
- fit_reference_coordinate_system: 基于参考点拟合坐标系
- convert_eds_data_to_relative_dataframe: 矩阵转相对坐标 DataFrame
- knn_match_mech_to_eds_df: KNN 匹配融合 NanoInd 与 EDS 数据
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.neighbors import KDTree

def read_single_eds_csv_simple(file_path, matrix_shape):
    """
    单文件读取器：读取单个元素EDS CSV

    定位 'X/Y' 标志行作为数据矩阵起始，读取后续数值矩阵并转置。

    参数：
    - file_path: CSV 文件路径
    - matrix_shape: 期望的矩阵尺寸 (行, 列)

    返回：
    - matrix: 转置后的二维 numpy 数组
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 定位数据矩阵起始行（以 'X/Y' 开头的行）
    data_start_idx = None
    for idx, line in enumerate(lines):
        if line.strip() == '':
            continue
        if line.strip().startswith('X/Y'):
            data_start_idx = idx
            break

    if data_start_idx is None:
        raise ValueError("未找到数据矩阵起始行（缺少X/Y标志）")

    # 跳过表头，读取数值矩阵；去掉首列索引和末列空列，再转置为 (rows_y, cols_x)
    df = pd.read_csv(file_path, skiprows=data_start_idx+1, header=None)
    matrix = df.iloc[:, 1:-1].values.T

    # 校验矩阵尺寸是否与预期一致
    if matrix.T.shape != matrix_shape:
        raise ValueError(f"数据矩阵尺寸不匹配，期望{matrix_shape}，实际{matrix.shape}")

    return matrix


def read_eds_folder_simple(folder_path, matrix_shape):
    """
    批量读取EDS文件夹下所有元素矩阵
    - 统一Matrix尺寸
    - 元素名由CSV文件名自动推断

    参数：
    - folder_path: 文件夹路径
    - matrix_shape: (行, 列) 所有元素通用矩阵尺寸

    返回：
    - element_list: 元素列表
    - eds_data: dict，元素名 ➔ 元素矩阵 (np.array)
    """

    element_list = []
    eds_data = {}

    # 遍历文件夹，读取所有 .csv 元素文件
    for file_name in sorted(os.listdir(folder_path)):
        if not file_name.endswith('.csv'):
            continue

        # 以文件名（去掉扩展名并大写）作为元素名
        elem = file_name.replace('.csv', '').upper()

        file_path = os.path.join(folder_path, file_name)
        matrix = read_single_eds_csv_simple(file_path, matrix_shape)

        element_list.append(elem)
        eds_data[elem] = matrix

    return element_list, eds_data


def build_eds_physical_grid(matrix_shape_after_transpose, field_width_mm):
    """
    根据 EDS 矩阵（已转置）和横向物理宽度，推算物理坐标网格（单位：μm）

    假设像素为正方形，依据横向宽度与列数比例推导纵向宽度。

    参数：
    - matrix_shape_after_transpose: tuple，转置后的矩阵 shape = (rows_y, cols_x)
    - field_width_mm: 横向 x 方向的扫描宽度（单位 mm）

    返回：
    - x_coords: 横向 x 方向物理坐标数组，长度 = cols_x
    - y_coords: 纵向 y 方向物理坐标数组，长度 = rows_y
    """

    rows_y, cols_x = matrix_shape_after_transpose
    field_width_x_um = field_width_mm * 1000  # 转换为微米

    # 根据比例推导 y 方向物理宽度
    field_width_y_um = field_width_x_um * (rows_y / cols_x)

    # 生成均匀分布的物理坐标
    x_coords = np.linspace(0, field_width_x_um, num=cols_x)
    y_coords = np.linspace(0, field_width_y_um, num=rows_y)

    return x_coords, y_coords



def plot_eds_with_reference_points(matrix, x_coords, y_coords, x_axis_points, y_axis_points, cmap='gray'):
    """
    可视化EDS矩阵，叠加输入的参考点 (X轴点、Y轴点)

    参数：
    - matrix: EDS元素矩阵
    - x_coords: x方向物理坐标数组 (微米)
    - y_coords: y方向物理坐标数组 (微米)
    - x_axis_points: [(x,y),...]，手动指定的X轴参考点
    - y_axis_points: [(x,y),...]，手动指定的Y轴参考点
    - cmap: 热图颜色
    """

    fig, ax = plt.subplots(figsize=(8, 8))

    # 注意extent参数：左右上下
    im = ax.imshow(matrix, extent=[x_coords[0], x_coords[-1], y_coords[-1], y_coords[0]],
                   cmap='inferno', aspect='equal')
    plt.colorbar(im, label='Element Content')

    # 绘制X轴参考点
    if x_axis_points:
        x_axis_points = np.array(x_axis_points)
        ax.scatter(x_axis_points[:,0], x_axis_points[:,1], c='red', marker='x', s=80, label='X-axis points')

    # 绘制Y轴参考点
    if y_axis_points:
        y_axis_points = np.array(y_axis_points)
        ax.scatter(y_axis_points[:,0], y_axis_points[:,1], c='blue', marker='x', s=80, label='Y-axis points')

    ax.set_title('EDS Element Map with Reference Points')
    ax.set_xlabel('X (μm)')
    ax.set_ylabel('Y (μm)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return

def fit_reference_coordinate_system(x_axis_points, y_axis_points):
    """
    用几何法拟合 Origin, vx, vy（避免垂直斜率问题）

    通过最小二乘法求两条拟合直线的最近交点作为原点。

    参数：
    - x_axis_points: [(x, y), ...]
    - y_axis_points: [(x, y), ...]

    返回：
    - origin: np.array([x0, y0])
    - vx: np.array([vx_x, vx_y])
    - vy: np.array([vy_x, vy_y])
    """

    x_axis_points = np.array(x_axis_points)
    y_axis_points = np.array(y_axis_points)

    # X轴方向向量 & 线参考点（取首尾点的方向并单位化）
    p1 = np.mean(x_axis_points, axis=0)
    v1 = x_axis_points[-1] - x_axis_points[0]
    v1 = v1 / np.linalg.norm(v1)

    # Y轴方向向量 & 线参考点
    p2 = np.mean(y_axis_points, axis=0)
    v2 = y_axis_points[-1] - y_axis_points[0]
    v2 = v2 / np.linalg.norm(v2)

    # 解最短距离点对（最小二乘交点）
    A = np.column_stack([v1, -v2])  # [v1 | -v2]
    b = p2 - p1

    try:
        t = np.linalg.lstsq(A, b, rcond=None)[0]
        intersection = p1 + t[0] * v1
    except np.linalg.LinAlgError:
        raise ValueError("X/Y 轴拟合结果几何平行或不稳定，无法求交")

    origin = intersection
    vx = v1
    vy = v2

    return origin, vx, vy

def convert_to_relative_coordinates(x, y, origin, vx, vy):
    """
    将物理坐标 (x, y) 投影为相对坐标 (RelX, RelY)

    参数：
    - x, y: 原始坐标（可以是 ndarray）
    - origin: np.array([x0, y0]) 原点
    - vx, vy: 单位向量

    返回：
    - rel_x, rel_y: 相对坐标（单位：μm）
    """
    # 堆叠为 (N, 2) 坐标数组
    pos = np.stack([x, y], axis=-1)  # (N, 2)
    # 计算相对于原点的位移向量
    delta = pos - origin  # (N, 2)

    # 投影到 vx 和 vy 方向
    rel_x = np.dot(delta, vx)
    rel_y = np.dot(delta, vy)

    return rel_x, rel_y

def extract_relative_coordinates(matrix, x_coords, y_coords, origin, vx, vy):
    """
    将原始EDS矩阵转换为散点格式的相对坐标与值

    对矩阵每个像素生成对应的物理坐标，再转换为相对坐标。

    参数：
    - matrix: 原始EDS元素矩阵
    - x_coords, y_coords: 对应的物理坐标
    - origin, vx, vy: 相对坐标系定义

    返回：
    - rel_x: 相对横坐标 (1D array)
    - rel_y: 相对纵坐标 (1D array)
    - values: 原始含量值 (1D array)
    """
    # 构建二维网格并展平为 1D 数组
    xx, yy = np.meshgrid(x_coords, y_coords)
    x_flat = xx.flatten()
    y_flat = yy.flatten()
    values = matrix.flatten()

    # 将物理坐标转换为相对坐标
    rel_x, rel_y = convert_to_relative_coordinates(x_flat, y_flat, origin, vx, vy)
    return rel_x, rel_y, values


def convert_eds_data_to_relative_dataframe(eds_data, x_coords, y_coords, origin, vx, vy, decimal_places=1, save_path=None):
    """
    将多个元素矩阵转换为统一相对坐标下的DataFrame

    逐个元素转换为相对坐标散点，再按 RelX/RelY 对齐合并为一张宽表。

    参数：
    - eds_data: dict，元素名 -> EDS矩阵 (np.array)
    - x_coords, y_coords: 对应的物理坐标（μm）
    - origin, vx, vy: 相对坐标系定义
    - decimal_places: 相对坐标保留小数位数，默认1位
    - save_path: 输出文件路径，支持 .parquet /.pq 或 .csv（默认None）

    返回：
    - df: pandas DataFrame，包含RelX, RelY, 以及每个元素含量
    """

    result_df = None  # 初始化为空

    # 逐个元素处理，第一次初始化 DataFrame，后续追加列
    for idx, (element, matrix) in enumerate(eds_data.items()):
        # 转换该元素矩阵为相对坐标与含量
        rel_x, rel_y, values = extract_relative_coordinates(matrix, x_coords, y_coords, origin, vx, vy)

        # 保留一位小数
        rel_x = np.round(rel_x, decimals=decimal_places)
        rel_y = np.round(rel_y, decimals=decimal_places)

        if idx == 0:
            # 初始化结果DataFrame（仅一次）
            result_df = pd.DataFrame({
                'RelX': rel_x,
                'RelY': rel_y,
                element: values
            })
        else:
            # 后续只添加新列
            result_df[element] = values

    # 保存结果（根据扩展名自动选择 Parquet 或 CSV）
    if save_path:
        ext = os.path.splitext(save_path)[1].lower()
        if ext in {'.parquet', '.pq'}:
            result_df.to_parquet(save_path, index=False, engine='pyarrow')
        elif ext == '.csv':
            result_df.to_csv(save_path, index=False)
        else:
            raise ValueError(f"不支持的文件扩展名: {ext}")
        print(f"EDS 相对坐标数据已保存到: {save_path}")
    return result_df

def plot_element_relative_map(df, element_name, point_size=5, cmap='inferno'):
    """
    基于相对坐标可视化某一元素的分布图（散点热图）

    参数：
    - df: 包含 'RelX', 'RelY', 以及多个元素列的 DataFrame
    - element_name: 指定可视化的元素名（例如 'TA'）
    - point_size: 散点大小（默认 5）
    - cmap: 颜色映射（默认 inferno）
    """

    # 检查元素列是否存在
    if element_name not in df.columns:
        raise ValueError(f"元素 '{element_name}' 不在 DataFrame 中")

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(df['RelX'], df['RelY'], c=df[element_name], cmap=cmap, s=point_size)
    plt.colorbar(sc, label=f'{element_name} Content')
    plt.xlabel('RelX (μm)')
    plt.ylabel('RelY (μm)')
    plt.title(f'Element Map: {element_name} (Relative Coordinates)')
    plt.axis('equal')
    plt.grid(True)
    plt.show()

def get_cached_kdtree(eds_coords, cache_path='kdtree_eds.pkl'):
    """
    检查是否存在KDTree缓存，如有则加载，否则构建并保存

    利用 joblib 序列化 KDTree，避免每次重新构建。

    参数：
    - eds_coords: EDS数据中的坐标 (N, 2)
    - cache_path: KDTree缓存文件路径

    返回：
    - tree: KDTree对象
    """
    if os.path.exists(cache_path):
        print(f"已加载缓存 KDTree: {cache_path}")
        tree = joblib.load(cache_path)
    else:
        print(f"正在构建 KDTree 并缓存至: {cache_path}")
        tree = KDTree(eds_coords)
        joblib.dump(tree, cache_path)
    return tree


def knn_match_mech_to_eds_df(mech_df, eds_df, k=3, cache_path='kdtree_eds.pkl'):
    """
    基于K近邻从 EDS 数据提取元素信息并与纳米压痕数据对齐

    对每个压痕点，查找最近的 k 个 EDS 像素点，按距离倒数加权平均得到元素含量。

    参数：
    - mech_df: 纳米压痕 DataFrame（含 RelX, RelY, H, M, L）
    - eds_df: EDS元素 DataFrame（含 RelX, RelY, 各元素）
    - k: 近邻个数（默认3）
    - cache_path: KDTree缓存文件路径（默认 'kdtree_eds.pkl'）

    返回：
    - merged_df: 合并后的 DataFrame（RelX, RelY, H, M, L, 各元素）
    """
    # 1. 提取坐标数组
    eds_coords = eds_df[['RelX', 'RelY']].values
    mech_coords = mech_df[['RelX', 'RelY']].values

    # 2. 构建或加载 KDTree
    tree = get_cached_kdtree(eds_coords, cache_path=cache_path)

    # 3. 查询最近邻（返回距离和索引）
    dists, indices = tree.query(mech_coords, k=k)

    # 4. 提取元素列（排除坐标列）
    element_cols = [col for col in eds_df.columns if col not in ['RelX', 'RelY']]

    # 5. 逐压痕点加权合并元素含量
    merged_data = []
    for i, mech_row in mech_df.iterrows():
        idxs = indices[i]
        d = dists[i]
        # 距离倒数加权，避免除零加入极小值
        weights = 1 / (d + 1e-8)
        weights /= weights.sum()

        # 对每个元素按权重加权平均，结果保留一位小数
        element_vals = {
            elem: np.round(np.dot(weights, eds_df.iloc[idxs][elem].values), 1)
            for elem in element_cols
        }

        # 拼接力学性能与元素含量
        merged_data.append({
            'RelX': mech_row['RelX'],
            'RelY': mech_row['RelY'],
            'H': mech_row['H'],
            'M': mech_row['M'],
            'L': mech_row['L'],
            **element_vals
        })

    merged_df = pd.DataFrame(merged_data)
    return merged_df


def plot_multi_label_heatmap(df, label_list, coord_cols=('RelX', 'RelY'), binsize=0.1, cmap='inferno'):
    """
    多个标签列分别绘制子图（同一相对坐标系统）

    将散点数据栅格化为均匀网格，使用 imshow 绘制热图。

    参数：
    - df: DataFrame，包含坐标与多个标签
    - label_list: 要绘制的标签列名列表（如 ['H', 'M', 'TA']）
    - coord_cols: 坐标列名元组（默认 ('RelX', 'RelY')）
    - binsize: 网格尺寸（μm），默认 0.1
    - cmap: 颜色映射（默认 'inferno'）
    """

    # 1. 坐标准备（保留一位小数，避免浮点误差）
    df[coord_cols[0]] = np.round(df[coord_cols[0]], 1)
    df[coord_cols[1]] = np.round(df[coord_cols[1]], 1)

    x = df[coord_cols[0]].values
    y = df[coord_cols[1]].values

    # 网格边界
    xi = np.arange(x.min(), x.max() + binsize, binsize)
    yi = np.arange(y.min(), y.max() + binsize, binsize)
    xi_grid, yi_grid = np.meshgrid(xi, yi)

    # 子图布局（自动计算行列数）
    n_labels = len(label_list)
    ncols = int(np.ceil(np.sqrt(n_labels)))
    nrows = int(np.ceil(n_labels / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows), constrained_layout=True)
    axes = axes.flatten()

    # 逐标签栅格化并绘制热图
    for i, label in enumerate(label_list):
        z = df[label].values
        zi_grid = np.full_like(xi_grid, fill_value=np.nan, dtype=np.float64)

        # 将散点值映射到对应网格单元
        for relx, rely, val in zip(x, y, z):
            ix = np.digitize(relx, xi) - 1
            iy = np.digitize(rely, yi) - 1
            if 0 <= ix < xi_grid.shape[1] and 0 <= iy < xi_grid.shape[0]:
                zi_grid[iy, ix] = val

        ax = axes[i]
        im = ax.imshow(zi_grid, origin='upper',
                       extent=[xi[0], xi[-1], yi[-1], yi[0]],
                       cmap=cmap, aspect='equal')
        ax.set_title(f'{label} Distribution')
        ax.set_xlabel('RelX (μm)')
        ax.set_ylabel('RelY (μm)')
        fig.colorbar(im, ax=ax, fraction=0.045)

    # 隐藏多余子图
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle('Multi-Label Heatmaps in Relative Coordinate System', fontsize=18)
    plt.show()

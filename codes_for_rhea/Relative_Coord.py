"""
Relative_Coord.py
=================
NanoInd 相对坐标系构建与坐标转换模块。

功能：
- 基于 AxisX 和 AxisY 参考线上的压痕测试点，拟合相对坐标系的原点与方向向量
- 将绝对物理坐标 (PosX, PosY) 转换为相对坐标 (RelX, RelY)
- 提供批量转换、可视化等功能

主要函数：
- build_relative_coordinate_system: 建立相对坐标系并绘制示意图
- convert_to_relative_coordinates: 单点/数组坐标转换
- batch_convert_mechanical_csv_to_relative: 批量转换 NanoMech.csv 坐标
- plot_relative_coordinate_system: 绘制相对坐标系下的测试点分布
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from io import StringIO


def build_relative_coordinate_system(axisx_path, axisy_path, plot=True, reverse_x=True, reverse_y=True):
    """
    读取 AxisX 和 AxisY 文件夹，建立相对坐标系，并绘制示意图。
    - 原点基于AxisX-Y方向分别拟合
    - 方向矢量拟合，避免近垂直问题
    - 可翻转x/y方向以适配现实世界
    - 绘制渐变色表示压痕顺序

    参数：
    - axisx_path: AxisX 文件夹路径
    - axisy_path: AxisY 文件夹路径
    - plot: 是否绘制示意图（默认True）
    - reverse_x: 是否翻转X轴方向
    - reverse_y: 是否翻转Y轴方向

    返回：
    - origin: np.array([x0, y0])
    - vx: np.array([vx_x, vx_y])
    - vy: np.array([vy_x, vy_y])
    """

    def read_positions(folder_path):
        """读取文件夹下所有测试点的 PosX, PosY 均值，返回坐标数组"""
        pos_x_list = []
        pos_y_list = []
        for file_name in sorted(os.listdir(folder_path)):
            if not file_name.endswith('.txt'):
                continue
            file_path = os.path.join(folder_path, file_name)

            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # 过滤掉注释行与空行
            data_lines = [line.strip() for line in lines if not line.strip().startswith('//') and line.strip()]
            if not data_lines:
                continue

            # 解析压痕数据，提取 PosX 和 PosY 列
            df = pd.read_csv(StringIO('\n'.join(data_lines)), sep=r'\s+', names=[
                'Displacement', 'PosX', 'PosY', 'ForceA', 'ContactDepth', 'Hardness', 'Modulus'
            ])

            # 取该文件所有帧的平均坐标作为该测试点位置
            pos_x_list.append(df['PosX'].mean())
            pos_y_list.append(df['PosY'].mean())

        return np.array(pos_x_list), np.array(pos_y_list)

    # 1. 读取 AxisX 和 AxisY 参考线上的测试点坐标
    x_pos_x, x_pos_y = read_positions(axisx_path)
    y_pos_x, y_pos_y = read_positions(axisy_path)

    # 2. 计算原点：AxisY 点的 X 均值 与 AxisX 点的 Y 均值交叉点
    origin_x = np.mean(y_pos_x)  # 用AxisY点的X坐标均值
    origin_y = np.mean(x_pos_y)  # 用AxisX点的Y坐标均值
    origin = np.array([origin_x, origin_y])

    # 3. 计算 AxisX 方向向量（极差法，避免近垂直线斜率发散问题）
    delta_x = np.ptp(x_pos_x)
    delta_y = np.ptp(x_pos_y)
    vx = np.array([delta_x, delta_y])
    if np.linalg.norm(vx) == 0:
        raise ValueError("AxisX点分布异常，无法拟合方向向量")
    vx = vx / np.linalg.norm(vx)

    # 4. 计算 AxisY 方向向量
    delta_x = np.ptp(y_pos_x)
    delta_y = np.ptp(y_pos_y)
    vy = np.array([delta_x, delta_y])
    if np.linalg.norm(vy) == 0:
        raise ValueError("AxisY点分布异常，无法拟合方向向量")
    vy = vy / np.linalg.norm(vy)

    # 5. 根据配置翻转坐标轴方向，以匹配真实物理方向
    if reverse_x:
        vx = -vx
    if reverse_y:
        vy = -vy

    # 6. 动态计算箭头绘制长度（取 X 轴跨度的 10%）
    x_span = np.ptp(x_pos_x)
    arrow_scale = x_span * 0.1  # 10%跨度

    # 7. 绘制相对坐标系示意图（含参考点、原点、方向箭头）
    if plot:
        plt.figure(figsize=(8, 8))

        # --- AxisX散点：按照x坐标升序排序，用渐变色表示压痕顺序 ---
        sorted_idx_x = np.argsort(x_pos_x)
        sorted_x = x_pos_x[sorted_idx_x]
        sorted_y = x_pos_y[sorted_idx_x]
        color_x = np.linspace(0, 1, len(sorted_x))

        plt.scatter(sorted_x, sorted_y, c=color_x, cmap='Blues', s=20, label='AxisX points')

        # --- AxisY散点：按照y坐标升序排序，用渐变色表示压痕顺序 ---
        sorted_idx_y = np.argsort(y_pos_y)
        sorted_x2 = y_pos_x[sorted_idx_y]
        sorted_y2 = y_pos_y[sorted_idx_y]
        color_y = np.linspace(0, 1, len(sorted_x2))

        plt.scatter(sorted_x2, sorted_y2, c=color_y, cmap='Reds', s=20, label='AxisY points')

        # 绘制原点
        plt.scatter(origin[0], origin[1], c='green', marker='x', s=100, label='Origin O')

        # 偏移量大小（用于箭头起点偏移，避免与点重叠）
        offset_distance = x_span * 0.05  # 比如取x轴跨度的2%

        # 计算垂直方向单位向量（用于箭头起点偏移）
        vx_perp = np.array([-vx[1], vx[0]])  # X轴方向的垂直向量
        vy_perp = np.array([-vy[1], vy[0]])  # Y轴方向的垂直向量

        # 计算偏移后的箭头起点（沿垂直方向偏移）
        origin_x_arrow = origin[0] + vx_perp[0] * offset_distance
        origin_y_arrow = origin[1] - vx_perp[1] * offset_distance
        origin_x_arrow_y = origin[0] + vy_perp[0] * offset_distance
        origin_y_arrow_y = origin[1] + vy_perp[1] * offset_distance

        # 绘制X轴方向箭头
        plt.arrow(origin_x_arrow, origin_y_arrow,
                  vx[0] * arrow_scale, vx[1] * arrow_scale,
                  color='green', width=1, head_width=5, head_length=5)

        # 绘制Y轴方向箭头
        plt.arrow(origin_x_arrow_y, origin_y_arrow_y,
                  vy[0] * arrow_scale, vy[1] * arrow_scale,
                  color='purple', width=1, head_width=5, head_length=5)

        # 标注正方向文字
        plt.text(origin_x_arrow + vx[0] * arrow_scale * 1.1,
                 origin_y_arrow + vx[1] * arrow_scale * 1.1,
                 'X+', color='green', fontsize=16)

        plt.text(origin_x_arrow_y + vy[0] * arrow_scale * 1.1,
                 origin_y_arrow_y + vy[1] * arrow_scale * 1.1,
                 'Y+', color='purple', fontsize=16)

        # 坐标轴标签
        plt.title('Relative Coordinate System')
        plt.xlabel('PosX (μm)')
        plt.ylabel('PosY (μm)')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')

        # 反转X、Y方向以符合现实世界
        plt.gca().invert_xaxis()
        plt.gca().invert_yaxis()

        plt.show()

    print(f"相对坐标系建立成功，Origin: ({origin[0]:.2f}, {origin[1]:.2f})")
    return origin, vx, vy

def convert_to_relative_coordinates(posx, posy, origin, vx, vy, decimal_places=1):
    """
    将纳米压痕测试点的绝对坐标 (posx, posy) 转换为相对坐标系下的坐标 (RelX, RelY)

    通过向量投影计算：将绝对坐标减去原点后，分别投影到 vx 和 vy 方向。

    参数：
    - posx: 单个点或数组，绝对X坐标
    - posy: 单个点或数组，绝对Y坐标
    - origin: 原点坐标 np.array([x0, y0])
    - vx: X轴方向单位向量 np.array([vx_x, vx_y])
    - vy: Y轴方向单位向量 np.array([vy_x, vy_y])
    - decimal_places: 小数位数（默认保留1位小数）

    返回：
    - RelX, RelY：相对坐标，可用于进一步匹配
    """

    # 将输入坐标堆叠为 (N, 2) 的数组
    pos = np.vstack((np.array(posx), np.array(posy))).T  # (N, 2) shape
    origin = np.array(origin).reshape(1, 2)

    # 计算相对于原点的位移向量
    vec = pos - origin

    # 分别投影到 vx 和 vy 方向，得到相对坐标
    rel_x = np.dot(vec, vx)
    rel_y = np.dot(vec, vy)

    # 保留指定小数位
    rel_x = np.round(rel_x, decimals=decimal_places)
    rel_y = np.round(rel_y, decimals=decimal_places)

    return rel_x, rel_y


def batch_convert_mechanical_csv_to_relative(mech_csv_path, origin, vx, vy, save_path=None, decimal_places=1):
    """
    批量将 NanoMech.csv 中的 X, Y 坐标转换为相对坐标系，并输出新的 DataFrame

    参数：
    - mech_csv_path: 力学性能CSV文件路径（如 '../data/NanoInd/Sample_mech/NanoMech.csv'）
    - origin: 原点 np.array([x0, y0])
    - vx: X轴单位向量 np.array([vx_x, vx_y])
    - vy: Y轴单位向量 np.array([vy_x, vy_y])
    - save_path: 输出文件的保存路径，支持 .parquet /.pq 或 .csv（默认None，不保存）
    - decimal_places: 相对坐标保留的小数位数，默认1位

    返回：
    - new_df: 转换后的DataFrame，包含 RelX, RelY, H, M, L
    """

    # 读取原始CSV
    df = pd.read_csv(mech_csv_path)

    # 确保必要字段存在
    required_columns = ['X', 'Y', 'H', 'M', 'L']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"缺少必要字段：{col}")

    # 提取 X, Y 绝对坐标
    posx = df['X'].values
    posy = df['Y'].values

    # 调用坐标转换函数，得到相对坐标
    rel_x, rel_y = convert_to_relative_coordinates(posx, posy, origin, vx, vy, decimal_places=decimal_places)

    # 构建新的 DataFrame，保留力学性能列
    new_df = pd.DataFrame({
        'RelX': rel_x,
        'RelY': rel_y,
        'H': df['H'],
        'M': df['M'],
        'L': df['L']
    })

    # 保存结果（如果指定了路径），根据扩展名自动选择 Parquet 或 CSV 格式
    if save_path:
        ext = os.path.splitext(save_path)[1].lower()
        if ext in {'.parquet', '.pq'}:
            new_df.to_parquet(save_path, index=False, engine='pyarrow')
        elif ext == '.csv':
            new_df.to_csv(save_path, index=False)
        else:
            raise ValueError(f"不支持的文件扩展名: {ext}")
        print(f"已保存转换后的数据到: {save_path}")

    return new_df


def plot_relative_coordinate_system(df, origin, vx, vy, scale=40, offset_ratio=0.05):
    """
    绘制纳米压痕测试点的相对坐标分布，并标出原点与坐标轴方向
    （箭头起点沿垂直方向偏移，箭头加粗）

    参数：
    - df: 包含 RelX 和 RelY 的 DataFrame
    - origin: 原点 np.array([x0, y0])
    - vx: x轴单位向量 np.array([vx_x, vx_y])
    - vy: y轴单位向量 np.array([vy_x, vy_y])
    - scale: 坐标轴方向箭头长度（单位：微米）
    - offset_ratio: 箭头起点偏移比例（默认2%）
    """

    plt.figure(figsize=(8, 8))
    # 绘制点阵
    plt.scatter(df['RelX'], df['RelY'], s=10, c='blue', label='Test Points')

    # 绘制原点
    plt.scatter(0, 0, c='red', marker='x', s=100, label='Origin (0,0)')

    # 相对坐标可视化，强制使用标准正方向（此时 vx、vy 在相对坐标系下即为标准基）
    vx = np.array([1.0, 0.0])
    vy = np.array([0.0, 1.0])

    # 计算整体跨度用于动态偏移量
    x_span = np.ptp(df['RelX'].values)
    offset_distance = x_span * offset_ratio

    # 计算垂直方向向量
    vx_perp = np.array([-vx[1], vx[0]])
    vy_perp = np.array([-vy[1], vy[0]])

    # 偏移起点
    origin_x_arrow = 0 + vx_perp[0] * offset_distance
    origin_y_arrow = 0 - vx_perp[1] * offset_distance
    origin_x_arrow_y = 0 + vy_perp[0] * offset_distance
    origin_y_arrow_y = 0 + vy_perp[1] * offset_distance

    # 绘制X轴方向箭头
    plt.arrow(origin_x_arrow, origin_y_arrow,
              vx[0]*scale, vx[1]*scale,
              color='green', width=3, head_width=5, head_length=5)

    # 绘制Y轴方向箭头
    plt.arrow(origin_x_arrow_y, origin_y_arrow_y,
              vy[0]*scale, vy[1]*scale,
              color='purple', width=3, head_width=5, head_length=5)

    # 标注正方向
    plt.text(origin_x_arrow + vx[0]*scale*1.1,
             origin_y_arrow + vx[1]*scale*1.1,
             'X+', color='green', fontsize=24)

    plt.text(origin_x_arrow_y + vy[0]*scale*1.1,
             origin_y_arrow_y + vy[1]*scale*1.1,
             'Y+', color='purple', fontsize=24)

    # 标题、标签
    plt.title('Nanoindentation Test Points (Relative Coordinate System)')
    plt.xlabel('RelX (μm)')
    plt.ylabel('RelY (μm)')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.show()

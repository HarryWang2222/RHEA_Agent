"""
IndentData_processing.py
========================
NanoInd 力学性能数据提取模块。

功能：
- 遍历 NanoInd 测试数据文件夹（按 Area 子目录组织）
- 从每个 .txt 文件中提取坐标 (PosX, PosY)、硬度 H、模量 M、Load Drop 硬度 L
- 输出汇总为 NanoMech.csv，供后续相对坐标转换使用

主要函数：
- extract_mechanical_properties: 批量提取力学性能并返回 DataFrame
"""

import os
import shutil
import re
import pandas as pd
import numpy as np
from tqdm import tqdm

from config_loader import get_active_sample_name

def extract_mechanical_properties(
    root_path,
    contact_depth_min=0.02,
    contact_depth_max=0.05,
    load_drop_threshold=1
):
    """
    从纳米压痕数据中提取力学性能（每个文件对应一条记录）

    遍历 root_path 下所有以 'Area' 开头的子目录，读取其中 .txt 测试文件，
    计算每个压痕点的平均坐标、指定 Contact Depth 范围内的平均 Hardness/Modulus，
    以及 Load Drop 点处的 Hardness。

    参数说明：
    - root_path: 根路径（例如 '../data/NanoInd/SampleName/'）
    - contact_depth_min/max: 用于筛选有效 H/M 的 Contact Depth 范围（单位 um）
    - load_drop_threshold: 判断 load drop 所需连续下降点数（默认1）

    返回：
    - DataFrame，列：X, Y, H, M, L
    """
    data_list = []
    all_files = []
    # 遍历 Area 子目录，收集所有待处理的 .txt 文件
    for area_folder in sorted(os.listdir(root_path)):
        area_path = os.path.join(root_path, area_folder)
        if not os.path.isdir(area_path) or not area_folder.startswith("Area"):
            continue

        file_info_list = []
        for file_name in os.listdir(area_path):
            if file_name.endswith(".txt"):
                match = re.match(r'.*_(\d+)\.txt', file_name)
                if match:
                    index = int(match.group(1))
                    file_path = os.path.join(area_path, file_name)
                    file_info_list.append((index, file_path))


        # 按文件名中的序号排序，保证处理顺序一致
        for index, file_path in sorted(file_info_list, key=lambda x: x[0]):
            all_files.append((file_path, index))

    # 逐文件读取并提取力学参数
    for file_path, index in tqdm(all_files, desc="Processing files"):
        try:
            # 跳过注释行，读取有效数据
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            data_lines = [line.strip() for line in lines if not line.strip().startswith('//') and line.strip()]
            if not data_lines:
                continue

            # 使用 StringIO 将过滤后的文本转为内存文件对象，供 pandas 读取
            from io import StringIO
            data_str = '\n'.join(data_lines)

            # 按固定列顺序加载数据
            df = pd.read_csv(StringIO(data_str), sep=r'\s+', names=[
                'Displacement', 'PosX', 'PosY', 'ForceA', 'ContactDepth', 'Hardness', 'Modulus'
            ])

            # 坐标取平均并保留一位小数，作为该压痕点的代表位置
            x = round(df['PosX'].mean(), 1)
            y = round(df['PosY'].mean(), 1)

            # 根据 Contact Depth 范围筛选有效数据，计算平均 Hardness 和 Modulus
            df_range = df[(df['ContactDepth'] >= contact_depth_min) & (df['ContactDepth'] <= contact_depth_max)]
            h = df_range['Hardness'].mean() if not df_range.empty else np.nan
            m = df_range['Modulus'].mean() if not df_range.empty else np.nan

            # Load Drop 检测：寻找 ForceA 首次连续下降 load_drop_threshold 次的点
            force = df['ForceA'].values
            drop_point = None
            for i in range(len(force) - load_drop_threshold):
                window = force[i:i + load_drop_threshold + 1]
                if all(np.diff(window) < 0):
                    drop_point = i + load_drop_threshold
                    break
            # 取 Load Drop 点对应的 Hardness 作为 L；若未检测到则记为 NaN
            l = df.iloc[drop_point]['Hardness'] if drop_point is not None else np.nan

            # 收集当前压痕点的结果
            data_list.append({
                'X': x,
                'Y': y,
                'H': round(h,0),
                'M': round(m,0),
                'L': round(l,0)
            })

        except Exception as e:
            # 异常处理：打印失败文件路径并继续处理其余文件
            print(f"文件读取失败: {file_path} - {e}")

    return pd.DataFrame(data_list)



if __name__ == '__main__':
    # 获取当前激活的样品名称
    Sample_name = get_active_sample_name()

    # 提取力学性能（根据实际样品调整 Contact Depth 范围）
    df_mech = extract_mechanical_properties('../data/NanoInd/{}/'.format(Sample_name),
    contact_depth_min=0.04,
    contact_depth_max=0.09,
    load_drop_threshold=1
)
    # 保存结果到 output 目录
    os.makedirs('../output/IndentData/{}/'.format(Sample_name), exist_ok=True)
    df_mech.to_csv('../output/IndentData/{}/NanoMech.csv'.format(Sample_name), index=False)

    # 同步拷贝到 data 目录，供后续相对坐标转换模块读取
    mech_dir = '../data/NanoInd/{}_mech'.format(Sample_name)
    os.makedirs(mech_dir, exist_ok=True)
    shutil.copy2('../output/IndentData/{}/NanoMech.csv'.format(Sample_name),
                 os.path.join(mech_dir, 'NanoMech.csv'))
    print(f"NanoMech.csv 已自动拷贝到: {mech_dir}/")

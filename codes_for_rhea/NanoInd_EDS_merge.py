"""
NanoInd_EDS_merge.py
====================
NanoInd 压痕数据与 EDS 能谱数据的融合脚本。

工作流程：
1. 建立 NanoInd 相对坐标系（基于 AxisX / AxisY 参考线）
2. 读取并转换 NanoInd 力学性能数据为相对坐标
3. 读取 EDS 元素矩阵数据，构建物理坐标网格
4. 基于手动选取的参考点拟合 EDS 相对坐标系
5. 将 EDS 元素矩阵转换为相对坐标 DataFrame
6. 使用 KNN（KDTree 缓存）将 EDS 元素含量匹配到每个压痕点
7. 计算像素级原子百分比并保存
8. 将融合结果写入 DuckDB 数据库（merged_data 表与 EDS_original 表）

依赖模块：
- config_loader: 样品名、对齐配置、元素数据配置
- Relative_Coord: 坐标系建立与转换
- EDS_processing: EDS 读取、坐标转换、KNN 匹配
"""

import os
import shutil
import numpy as np
import duckdb

from config_loader import (
    get_active_sample_name,
    get_alignment_config,
    get_eds_source_config,
    get_nanoind_axis_config,
    load_elements_data,
)
from Relative_Coord import (build_relative_coordinate_system, convert_to_relative_coordinates,
                            batch_convert_mechanical_csv_to_relative, plot_relative_coordinate_system)
from EDS_processing import (read_eds_folder_simple,build_eds_physical_grid,
                            plot_eds_with_reference_points, fit_reference_coordinate_system,
                            convert_eds_data_to_relative_dataframe,plot_element_relative_map,
                            knn_match_mech_to_eds_df, plot_multi_label_heatmap)


class EDS_para():
    """
    EDS 参数容器类。

    属性：
    - shape: EDS 矩阵尺寸 (rows, cols)
    - width: EDS 扫描场宽（单位：mm）
    """
    def __init__(self, matrix_shape, field_width):
        self.shape = matrix_shape
        self.width = field_width

# 获取当前激活的样品名称
Sample_name = get_active_sample_name()

# ---------- 步骤1：建立 NanoInd 相对坐标系 ----------
nanoind_axis_cfg = get_nanoind_axis_config()
origin_ind, vx_ind, vy_ind = build_relative_coordinate_system(
    axisx_path='../data/NanoInd/{}_axis/AxisX/'.format(Sample_name),
    axisy_path='../data/NanoInd/{}_axis/AxisY/'.format(Sample_name),
    plot=True,
    reverse_x=nanoind_axis_cfg["reverse_x"],
    reverse_y=nanoind_axis_cfg["reverse_y"]
)

# ---------- 步骤2：读取 NanoInd 力学性能数据 ----------
mech_csv_path = '../data/NanoInd/{}_mech/NanoMech.csv'.format(Sample_name)
if not os.path.exists(mech_csv_path):
    # 若 data 目录下不存在，尝试从 output 目录自动拷贝
    fallback_path = '../output/IndentData/{}/NanoMech.csv'.format(Sample_name)
    if os.path.exists(fallback_path):
        os.makedirs(os.path.dirname(mech_csv_path), exist_ok=True)
        shutil.copy2(fallback_path, mech_csv_path)
        print(f"已从 {fallback_path} 自动拷贝 NanoMech.csv 到 {mech_csv_path}")
    else:
        raise FileNotFoundError(f"找不到 NanoMech.csv: 已检查 {mech_csv_path} 和 {fallback_path}")

# 将力学性能数据转换为相对坐标，并保存为 Parquet
NanoInd_df_rel = batch_convert_mechanical_csv_to_relative(
    mech_csv_path=mech_csv_path,
    origin=origin_ind,
    vx=vx_ind,
    vy=vy_ind,
    save_path='../data/NanoInd/{}_mech/NanoMech_relative.parquet'.format(Sample_name)
)

# 绘制 NanoInd 相对坐标系下的测试点分布
plot_relative_coordinate_system(
    df=NanoInd_df_rel,
    origin=origin_ind,
    vx=vx_ind,
    vy=vy_ind,
    scale=40
)


# ---------- 步骤3：读取 EDS 配置与数据 ----------
eds_cfg = get_alignment_config("eds")
eds_para = EDS_para(
    matrix_shape=tuple(eds_cfg["matrix_shape"]),
    field_width=eds_cfg["field_width_mm"]
)

# 批量读取 EDS 数据（source=csv：每元素一个 CSV；source=spd：用 exspy 读取 EDAX .spd 原始谱图）
eds_src_cfg = get_eds_source_config()
# unmix_zaf 输出已是逐像素物理 at.%（行和≈100，零计数像素为 NaN），
# 下游不再做行归一化
already_atpct = (eds_src_cfg["source"] == "spd"
                 and eds_src_cfg["spd_extraction_method"] == "unmix_zaf")
if eds_src_cfg["source"] == "spd":
    from EDS_raw_processing import load_eds_from_spd
    if not eds_src_cfg["spd_file"]:
        raise ValueError(
            "EDS source 为 'spd' 但未配置 spd_file，"
            "请在 configs/config.json 的 samples.<name>.eds 中设置 spd_file（相对 data/ 的路径）"
        )
    spd_path = os.path.join('../data', eds_src_cfg["spd_file"])
    element_list, eds_data, spd_field_width = load_eds_from_spd(
        spd_path=spd_path,
        element_lines=eds_src_cfg["element_lines"],
        fallback_field_width_mm=eds_para.width,
        orientation=eds_src_cfg["spd_orientation"],
        energy_calib=eds_src_cfg["spd_energy_calib"],
        method=eds_src_cfg["spd_extraction_method"],
        resolution_mnka=eds_src_cfg["spd_resolution_mnka"],
        zaf_cfg=eds_src_cfg.get("spd_zaf"),
        lazy=True,
    )
    # field_width 优先取 .spd 元数据标定，元数据缺失时回退 config 的 field_width_mm
    eds_para.width = spd_field_width
    # 校验提取矩阵形状与 config matrix_shape 是否一致（注意 matrix_shape 为转置前尺寸 (cols_x, rows_y)）
    expected_shape = (eds_para.shape[1], eds_para.shape[0])
    for elem, matrix in eds_data.items():
        if matrix.shape != expected_shape:
            print(f"警告: {elem} 的 spd 提取矩阵形状 {matrix.shape} 与 config matrix_shape "
                  f"{eds_para.shape}（转置后应为 {expected_shape}）不一致，"
                  f"请检查 spd_orientation 或 matrix_shape 配置")
            break
else:
    element_list, eds_data = read_eds_folder_simple('../data/EDS/{}/'.format(Sample_name), eds_para.shape)

# 以 TA 元素矩阵为基准，获取矩阵尺寸并构建物理坐标网格
matrix_select = eds_data['TA']
matrix_shape = matrix_select.shape
x_coords, y_coords = build_eds_physical_grid(matrix_shape, eds_para.width)
# 翻转 y 轴坐标（匹配真实物理方向，使图像原点与物理原点一致）
y_coords = y_coords[::-1]

# 从配置中读取手动选取的 EDS 参考坐标轴点（单位：μm）
x_axis_points = [tuple(p) for p in eds_cfg["x_axis_points"]]
y_axis_points = [tuple(p) for p in eds_cfg["y_axis_points"]]

# 可视化 EDS 矩阵并叠加参考点，用于人工校验
plot_eds_with_reference_points(matrix_select, x_coords, y_coords, x_axis_points, y_axis_points)

# ---------- 步骤4：拟合 EDS 相对坐标系并转换 ----------
origin_eds, vx_eds, vy_eds = fit_reference_coordinate_system(x_axis_points, y_axis_points)

# 将 EDS 数据转换为相对坐标 DataFrame 并保存
os.makedirs('../data/EDS/{}_rel'.format(Sample_name), exist_ok=True)
EDS_df_rel = convert_eds_data_to_relative_dataframe(
    eds_data=eds_data,
    x_coords=x_coords,
    y_coords=y_coords,
    origin=origin_eds,
    vx=vx_eds,
    vy=vy_eds,
    save_path='../data/EDS/{}_rel/EDS_Relative_Data.parquet'.format(Sample_name)
)

# 绘制 EDS 相对坐标系下的元素分布图（以 TA 为例）
plot_element_relative_map(EDS_df_rel, element_name='TA')

# ---------- 步骤5：KNN 匹配融合 NanoInd 与 EDS 数据 ----------
kdtree_cache_path = '../cache/kdtree_{}.pkl'.format(Sample_name)
if already_atpct:
    # unmix_zaf 的零计数像素为全元素 NaN：剔除后再做 KNN，避免 NaN 加权污染。
    # 坐标集变化后原全网格 KDTree 缓存不再适用，改用独立缓存文件
    nan_mask = EDS_df_rel[element_list].isna()
    all_nan = nan_mask.all(axis=1)
    partial_nan = nan_mask.any(axis=1) & ~all_nan
    if partial_nan.any():
        raise ValueError(
            f"unmix_zaf 提取结果出现 {int(partial_nan.sum())} 行部分元素 NaN"
            f"（预期 NaN 只出现在 5 元素全零计数的像素），请检查提取结果")
    if all_nan.any():
        print(f"unmix_zaf：剔除 {int(all_nan.sum())}/{len(EDS_df_rel)} 个"
              f"零计数（全 NaN）EDS 像素行后再做 KNN")
        EDS_df_rel = EDS_df_rel.loc[~all_nan].reset_index(drop=True)
        kdtree_cache_path = '../cache/kdtree_{}_atpct.pkl'.format(Sample_name)
merged_df = knn_match_mech_to_eds_df(
    mech_df=NanoInd_df_rel,
    eds_df=EDS_df_rel,
    k=5,
    cache_path=kdtree_cache_path
)

# ---------- 步骤6：生成像素级原子百分比版本（用于 EDS_original 表）----------
elements_data = load_elements_data()
element_cols = list(elements_data["column_to_symbol"].keys())
eds_atpct_df = EDS_df_rel.copy()
if already_atpct:
    # unmix_zaf 输出已是逐像素物理 at.%（行和≈100），跳过一次行归一化，仅保留两位小数
    eds_atpct_df[element_cols] = eds_atpct_df[element_cols].round(2)
else:
    # 行归一化：各元素值除以该行总和，转换为原子百分比
    row_sums = eds_atpct_df[element_cols].sum(axis=1).replace(0, np.nan)
    for col in element_cols:
        eds_atpct_df[col] = (eds_atpct_df[col] / row_sums * 100).round(2)

# 保存原子百分比 Parquet
eds_atpct_parquet = '../data/EDS/{}_rel/EDS_Relative_Data_atpct.parquet'.format(Sample_name)
eds_atpct_df.to_parquet(eds_atpct_parquet, index=False, engine='pyarrow')

# ---------- 步骤7：创建输出目录并保存融合结果 ----------
os.makedirs('../output/database', exist_ok=True)
os.makedirs('../cache', exist_ok=True)

# 为融合数据添加自增主键 sample_id
merged_df.insert(0, 'sample_id', range(len(merged_df)))

# 保存融合结果为 Parquet
merged_parquet_path = '../output/database/Merged_Data_{}.parquet'.format(Sample_name)
merged_df.to_parquet(merged_parquet_path, index=False, engine='pyarrow')

# ---------- 步骤8：写入 DuckDB 数据库 ----------
db_dir = '../data/database'
os.makedirs(db_dir, exist_ok=True)
db_path = os.path.join(db_dir, '{}.db'.format(Sample_name))
with duckdb.connect(db_path) as conn:
    # 创建或替换 merged_data 表
    conn.execute("DROP TABLE IF EXISTS merged_data")
    conn.execute(
        "CREATE TABLE merged_data AS SELECT * FROM read_parquet(?)",
        [merged_parquet_path]
    )
    # 尝试添加主键；若不支持则退而为唯一索引
    try:
        conn.execute("ALTER TABLE merged_data ADD PRIMARY KEY (sample_id)")
    except Exception:
        conn.execute("CREATE UNIQUE INDEX idx_merged_data_sample_id ON merged_data(sample_id)")

# ---- 写入 EDS_original（像素级原始 EDS 数据，含相对坐标）----
eds_parquet_path = '../data/EDS/{}_rel/EDS_Relative_Data_atpct.parquet'.format(Sample_name)
with duckdb.connect(db_path) as conn:
    conn.execute("DROP TABLE IF EXISTS EDS_original")
    conn.execute(
        "CREATE TABLE EDS_original AS SELECT * FROM read_parquet(?)",
        [eds_parquet_path]
    )
    # 显式添加 pixel_id 主键
    try:
        conn.execute("ALTER TABLE EDS_original ADD COLUMN pixel_id INTEGER")
        conn.execute("UPDATE EDS_original SET pixel_id = rowid")
        conn.execute("ALTER TABLE EDS_original ADD PRIMARY KEY (pixel_id)")
    except Exception:
        conn.execute("CREATE UNIQUE INDEX idx_eds_original_pixel_id ON EDS_original(pixel_id)")
    print("EDS_original table created.")

# 可选：绘制多标签热图
# labels_to_plot = ['H', 'M', 'HF', 'NB', 'TA', 'TI', 'ZR']
# plot_multi_label_heatmap(merged_df, label_list=labels_to_plot)

print('end of processing!')

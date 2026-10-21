"""
Data_preprocessing.py
=====================
Step 5 数据预处理与成分空间分析脚本。

整体功能：
    读取融合后的实验数据，完成成分归一化、衍生特征计算、
    缺失值清洗，并将结果写回 DuckDB 数据库；随后执行 PCA 降维，
    分析成分空间分布并绘制 2D/3D 可视化图。

输入：
    - DuckDB 数据库：../data/database/{sample}.db，表名 merged_data
    - 流水线配置参数（检测下限 delta、标准成分、最大允许偏差等）
    - 元素元数据（原子量、列名映射）

执行步骤：
    1. 建立 DuckDB 连接，读取 merged_data 表；
    2. 对仪器检测下限导致的 0 值进行替换（detection_delta）；
    3. 元素含量归一化为原子百分比（at.%）（spd+unmix_zaf 路径输入已是物理
       at.%，仅在 detection_delta 替换破坏行和时重新归一化回 100，再保留两位小数）；
    4. 计算各元素的重量百分比（wt.%）；
    5. 计算硬度/模量比值 H/M；
    6. 删除含 NaN 的行，写回数据库 Features 表，并导出 CSV；
    7. 执行 PCA（无标准化）降维，输出主成分构成与标准差；
    8. 计算各样本与标准合金成分的逐元素偏差，筛选容差内样本；
    9. 绘制 PCA 2D 与 3D 可视化图并保存。

输出：
    - DuckDB 表：Features（含主键/唯一索引 sample_id）
    - Parquet 中转文件：../data/database/{sample}_features.parquet
    - CSV 文件：../data/database/{sample}_processed.csv
    - 2D PCA 图：../output/figure/composition_space.png

注意：
    - 本脚本为顺序执行风格，未封装为函数，按块依次执行；
    - 使用 Parquet 作为 DuckDB 中转格式，避免 register 导致 Index 列泄漏。
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import duckdb
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D

from config_loader import (
    get_active_sample_name,
    get_eds_source_config,
    get_pipeline_config,
    load_elements_data,
)

# 获取当前样品名与数据库路径
sample = get_active_sample_name()
db_path = Path('../data/database') / f'{sample}.db'

# 加载流水线配置参数
pipeline_cfg = get_pipeline_config()
DETECTION_DELTA = pipeline_cfg["detection_delta"]
standard_comp = np.array(pipeline_cfg["standard_comp"])
max_allowed_deviation = pipeline_cfg["max_allowed_deviation"]

# 检查数据库文件是否存在
if not db_path.exists():
    raise FileNotFoundError(f'未找到数据库文件: {db_path}')

# 建立 DuckDB 连接并读取融合后的 merged_data 表
with duckdb.connect(str(db_path)) as conn:
    df = conn.execute('SELECT * FROM merged_data').fetchdf()

# 需要归一化的元素列（保持 HF, NB, TA, TI, ZR 顺序）
elements_data = load_elements_data()
element_cols = list(elements_data["column_to_symbol"].keys())

# 检测下限处理：将仪器检测下限导致的 0 值替换为一个小常数，避免后续百分比计算出错
df[element_cols] = df[element_cols].mask(df[element_cols] == 0, DETECTION_DELTA)

# unmix_zaf 路径的 merged_data 元素列已是物理 at.%（KNN 加权后的 at.%），
# 跳过一次行归一化，仅保留两位小数；csv/其他路径保持原行归一化逻辑
eds_src_cfg = get_eds_source_config()
already_atpct = (eds_src_cfg["source"] == "spd"
                 and eds_src_cfg["spd_extraction_method"] == "unmix_zaf")
if already_atpct:
    # detection_delta 替换会把 0.00 at.% 改成 0.3，破坏行和=100；
    # 替换后重新归一化回 100（delta 替换的意义是避免 0 分数导致 log(0) 等计算错误）
    row_sums = df[element_cols].sum(axis=1)
    atomic_percent = df[element_cols].div(row_sums, axis=0) * 100
    atomic_percent = atomic_percent.round(2)
else:
    # 逐行计算元素总和，防止除零
    row_sums = df[element_cols].sum(axis=1)
    row_sums = row_sums.replace(0, np.nan)

    # 将元素列转换为原子百分比（行归一化 × 100）
    atomic_percent = df[element_cols].div(row_sums, axis=0) * 100
    atomic_percent = atomic_percent.round(2)
df[element_cols] = atomic_percent

# 计算各元素的重量百分比（wt.%）
atomic_weights = elements_data["atomic_weights"]

atomic_fraction = atomic_percent / 100.0
weighted = atomic_fraction.mul(pd.Series(atomic_weights), axis=1)
total_weight = weighted.sum(axis=1).replace(0, np.nan)
for elem in element_cols:
    df[f'{elem}_wt'] = (weighted[elem] / total_weight * 100).round(2)

# 计算机械性能比值 H/M，并将无穷大替换为 NaN
df["H/M"] = df["H"] / df["M"]
df["H/M"] = df["H/M"].replace([np.inf, -np.inf], np.nan)

# 删除含 NaN 的行，确保后续 PCA 与建模无缺失值
df_clean = df.dropna(subset=element_cols).copy()
df_clean = df_clean.reset_index(drop=True)

# 将处理后的数据写回 DuckDB 数据库（使用 Parquet 中转，避免 register 导致 Index 列泄漏）
features_parquet_path = '../data/database/{}_features.parquet'.format(sample)
df_clean.to_parquet(features_parquet_path, index=False)
with duckdb.connect(str(db_path)) as conn:
    conn.execute('DROP TABLE IF EXISTS Features')
    conn.execute('CREATE TABLE Features AS SELECT * FROM read_parquet(?)', [features_parquet_path])
    # 尝试添加主键；若不支持则退而为唯一索引
    try:
        conn.execute("ALTER TABLE Features ADD PRIMARY KEY (sample_id)")
    except Exception:
        conn.execute("CREATE UNIQUE INDEX idx_features_sample_id ON Features(sample_id)")

# 同时导出为 CSV 供外部查看
df_clean.to_csv('../data/database/{}_processed.csv'.format(sample), index=False)

# 提取元素成分矩阵，用于 PCA
X = df_clean[element_cols].values

# 执行 PCA（不使用标准化），保留 3 个主成分
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X)

# 输出各主成分的元素载荷（权重）
loadings = pd.DataFrame(pca.components_.T, columns=[f'PCA{i+1}' for i in range(pca.n_components_)],
                        index=element_cols)
print("PCA主成分构成（各元素的权重）:")
print(loadings)

# 标准合金成分在主成分空间中的投影
standard_pca = pca.transform([standard_comp])

# 输出每个主成分的标准差（即 explained_variance 的平方根）
stds = np.sqrt(pca.explained_variance_)
for i, std in enumerate(stds):
    print(f'PCA Component {i+1}: 标准差 = {std:.4f}')

# 计算每个样本与标准成分的逐元素偏差（单位：原子百分比）
deviation = np.abs(X - standard_comp.reshape(1, -1))

# 判断是否所有元素的偏差都 <= 阈值，生成容差内样本掩码
within_tolerance_mask = (deviation <= max_allowed_deviation).all(axis=1)

# 拆分 PCA 投影结果
X_pca_2d = X_pca[:, :2]  # 前两个主成分
X_pca_3d = X_pca[:, :3]  # 三个主成分

# 2D 可视化：PCA 散点图，标注容差内样本与标准成分
plt.figure(figsize=(8, 6))
plt.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c='blue', s=10, label='All Samples')
plt.scatter(X_pca_2d[within_tolerance_mask, 0],
            X_pca_2d[within_tolerance_mask, 1],
            c='lightgray', s=25, alpha=0.9, label='Within ±25% Deviation')
plt.scatter(standard_pca[0, 0], standard_pca[0, 1],
            c='red', marker='x', s=100, label='Standard Composition', zorder=10)

plt.title('Composition Space (PCA 2D, Unscaled)')
plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.legend()
plt.grid(True)
plt.axis('equal')
os.makedirs('../output/figure', exist_ok=True)
plt.tight_layout()
plt.savefig('../output/figure/composition_space.png')
plt.show()

# 3D 可视化：PCA 三维散点图
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2],
           c='blue', s=8, alpha=0.5, label='All Samples')
ax.scatter(X_pca_3d[within_tolerance_mask, 0],
           X_pca_3d[within_tolerance_mask, 1],
           X_pca_3d[within_tolerance_mask, 2],
           c='gray', s=30, alpha=0.9, label='Within ±25% Deviation', zorder=5)
ax.scatter(standard_pca[0, 0], standard_pca[0, 1], standard_pca[0, 2],
           c='red', marker='x', s=100, label='Standard Composition', zorder=10)

ax.set_title('Composition Space (PCA 3D, Unscaled)')
ax.set_xlabel('PCA 1')
ax.set_ylabel('PCA 2')
ax.set_zlabel('PCA 3')
ax.legend()
plt.tight_layout()
plt.show()

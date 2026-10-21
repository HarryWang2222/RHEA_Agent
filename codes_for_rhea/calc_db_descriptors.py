from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd

from Property_calc import AlloyPropertyCalculator
from config_loader import get_active_sample_name, load_elements_data


# ========================== 可配置参数区域 ==========================
# 如果希望直接指定数据库路径，请在此处赋值，例如：DB_PATH = Path("../data/database/test.db")
DB_PATH: Path | None = None
# 当 DB_PATH 为空时，将使用数据库目录与样本名称组合得到最终路径
DB_DIRECTORY = Path("../data/database")
SAMPLE_NAME = get_active_sample_name()
# 输入表与输出表的名称，可根据需要修改
FEATURE_TABLE_NAME = "Features"
OUTPUT_TABLE_NAME = "PhysicalDescriptors"
# PROCESS_LIMIT = None 表示处理全部行；若只想处理前若干行，可设置为整数，例如 100
PROCESS_LIMIT: int | None = None
# =================================================================

# 数据库中存储的元素列，默认已经是原子百分比数据
elements_data = load_elements_data()
column_to_symbol = elements_data["column_to_symbol"]
ELEMENT_COLUMNS = list(column_to_symbol.keys())


def resolve_db_path() -> Path:
    """
    根据用户配置解析数据库路径。

    Returns:
        Path: 最终使用的 DuckDB 数据库文件路径。
    """
    if DB_PATH is not None:
        return Path(DB_PATH)
    return DB_DIRECTORY / f"{SAMPLE_NAME}.db"


def fetch_atomic_percentages(
    conn: duckdb.DuckDBPyConnection,
    limit: int | None = None,
) -> pd.DataFrame:
    """
    从数据库的 Features 表读取原子百分比数据。

    Parameters:
        conn (duckdb.DuckDBPyConnection): 已建立的 DuckDB 连接对象。
        limit (int | None): 读取的最大行数；为 None 时表示读取全部行。

    Returns:
        pd.DataFrame: 包含 sample_id 及各元素原子百分比列的数据框。
    """
    base_query = f'SELECT sample_id, {", ".join(ELEMENT_COLUMNS)} FROM {FEATURE_TABLE_NAME} ORDER BY sample_id'
    if limit is None:
        return conn.execute(base_query).fetchdf()
    return conn.execute(f"{base_query} LIMIT ?", [limit]).fetchdf()


def compute_descriptors(df: pd.DataFrame, calculator: AlloyPropertyCalculator) -> pd.DataFrame:
    """
    针对每一行原子百分比组成计算物理描述符。
    计算逻辑与 Property_calc.py 主函数保持一致，不引入质量百分比数据。

    Parameters:
        df (pd.DataFrame): 包含 sample_id 与原子百分比组成的数据框。
        calculator (AlloyPropertyCalculator): 合金物理性质计算器实例。

    Returns:
        pd.DataFrame: 包含 sample_id 与全部物理描述符列的数据框。
    """
    # 定义需要计算的物理描述符名称及对应计算函数
    feature_functions = [
        ("pauling_chi", calculator.calculate_pauling_chi),
        ("delta_chi_p", calculator.calculate_delta_chi_p),
        ("mixing_enthalpy", calculator.calculate_mixing_enthalpy),
        ("mixing_enthalpy_deviation", calculator.calculate_mixing_enthalpy_deviation),
        ("melting_point", calculator.calculate_melting_point),
        ("melting_point_deviation", calculator.calculate_melting_point_deviation),
        ("mixing_entropy", calculator.calculate_mixing_entropy),
        ("solid_solution_parameter", calculator.calculate_solid_solution_parameter),
        ("valence_electron_concentration", calculator.calculate_valence_electron_concentration),
        (
            "valence_electron_concentration_deviation",
            calculator.calculate_valence_electron_concentration_deviation,
        ),
        ("average_atomic_radius", calculator.calculate_average_atomic_radius),
        ("atomic_radius_deviation", calculator.calculate_atomic_radius_deviation),
        ("topological_size_deviation", calculator.calculate_topological_size_deviation),
        ("geometric_parameter", calculator.calculate_geometric_parameter),
        ("average_shear_modulus", calculator.calculate_average_shear_modulus),
        ("shear_modulus_deviation", calculator.calculate_shear_modulus_deviation),
        ("average_bulk_modulus", calculator.calculate_average_bulk_modulus),
        ("bulk_modulus_deviation", calculator.calculate_bulk_modulus_deviation),
        ("average_first_ionization_energy", calculator.calculate_average_first_ionization_energy),
        ("average_second_ionization_energy", calculator.calculate_average_second_ionization_energy),
    ]

    # 逐行遍历：将原子百分比转为摩尔分数后计算描述符
    records: list[dict[str, float]] = []
    for _, row in df.iterrows():
        # 只使用原子百分比，转换为 0-1 的摩尔分数
        composition = {
            column_to_symbol[col]: (row[col] / 100.0) for col in ELEMENT_COLUMNS
        }
        record = {}
        for name, func in feature_functions:
            record[name] = func(composition)
        records.append(record)

    # 将计算结果组装为 DataFrame，并在首列保留 sample_id
    result = pd.DataFrame(records)
    result.insert(0, 'sample_id', df['sample_id'].values)
    return result


def write_descriptors(conn: duckdb.DuckDBPyConnection, descriptors: pd.DataFrame, db_path: Path) -> None:
    """
    将计算得到的物理描述符写入数据库。
    使用 parquet 中转以避免 register 导致 Index 列泄漏。

    Parameters:
        conn (duckdb.DuckDBPyConnection): 已建立的 DuckDB 连接对象。
        descriptors (pd.DataFrame): 包含描述符的数据框。
        db_path (Path): 当前数据库文件路径，用于确定 parquet 临时文件存放位置。
    """
    # 先将描述符导出为 parquet 临时文件
    desc_parquet_path = db_path.parent / f"{SAMPLE_NAME}_descriptors.parquet"
    descriptors.to_parquet(str(desc_parquet_path), index=False)
    # 从 parquet 读取并创建或替换数据库表
    conn.execute(f"CREATE OR REPLACE TABLE {OUTPUT_TABLE_NAME} AS SELECT * FROM read_parquet(?)", [str(desc_parquet_path)])
    # 尝试添加主键，若失败则退而为 sample_id 创建唯一索引
    try:
        conn.execute(f"ALTER TABLE {OUTPUT_TABLE_NAME} ADD PRIMARY KEY (sample_id)")
    except Exception:
        conn.execute(f"CREATE UNIQUE INDEX idx_{OUTPUT_TABLE_NAME}_sample_id ON {OUTPUT_TABLE_NAME}(sample_id)")


def main() -> None:
    """
    主流程：解析数据库路径 -> 连接数据库 -> 读取原子百分比 -> 计算物理描述符 -> 写回数据库。
    """
    # 步骤 1：解析并校验数据库路径
    db_path = resolve_db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"未找到数据库文件: {db_path}")

    # 步骤 2：初始化物理性质计算器
    calculator = AlloyPropertyCalculator()

    # 步骤 3：连接数据库，检查 Features 表是否存在并读取数据
    with duckdb.connect(str(db_path)) as conn:
        tables = conn.execute("SHOW TABLES").fetchdf()
        if FEATURE_TABLE_NAME not in tables["name"].tolist():
            raise RuntimeError(f"数据库中不存在 {FEATURE_TABLE_NAME} 表，无法继续计算。")

        # 从 Features 表读取原子百分比组成（可受 PROCESS_LIMIT 限制）
        compositions = fetch_atomic_percentages(conn, PROCESS_LIMIT)
        if compositions.empty:
            raise RuntimeError(f"{FEATURE_TABLE_NAME} 表中没有可用数据。")

        # 步骤 4：计算物理描述符
        descriptors = compute_descriptors(compositions, calculator)

        # 步骤 5：将描述符结果写回数据库
        write_descriptors(conn, descriptors, db_path)

        print(
            f"已在 {db_path} 中创建/更新表 {OUTPUT_TABLE_NAME}，"
            f"共写入 {len(descriptors)} 条描述符记录。"
        )


if __name__ == "__main__":
    main()

"""
初始化或修复 RHEA_Kimi 的 DuckDB schema。

确保 merged_data、Features、PhysicalDescriptors、EBSDFeatures 及 EDS_original 表
均包含显式的 ``sample_id``（或 ``pixel_id``）列，并对其设置 PRIMARY KEY 约束。
若某表缺少该列，脚本会按 ``rowid`` 顺序为其填充。

同时检测并修复 EBSD 四张表（ebsd_pixels、ebsd_grains、ebsd_boundaries、ebsd_meta）
的主键约束与索引。

Usage examples
--------------
修复现有数据库::

    python init_schema.py --db-path ../data/database/test.db

脚本会打印 schema 报告并以返回码 0 退出。
"""

import argparse
import sys
from pathlib import Path

import duckdb

TABLES = ["merged_data", "Features", "PhysicalDescriptors", "EDS_original", "EBSDFeatures"]

# 各表对应的主键列名
PK_COLUMNS = {
    "merged_data": "sample_id",
    "Features": "sample_id",
    "PhysicalDescriptors": "sample_id",
    "EDS_original": "pixel_id",
    "EBSDFeatures": "sample_id",
}

EBSD_TABLES = ["ebsd_pixels", "ebsd_grains", "ebsd_boundaries", "ebsd_meta"]

EBSD_PK_COLUMNS = {
    "ebsd_pixels": "pixel_idx",
    "ebsd_grains": "grain_id",
    "ebsd_boundaries": "boundary_id",
    "ebsd_meta": "key",
}

# EBSD 表必须存在的索引
EBSD_INDEXES = {
    "ebsd_pixels": [
        ("ebsd_idx_pixels_xy", "x, y"),
        ("ebsd_idx_pixels_grain", "grain_id"),
        ("ebsd_idx_pixels_grid", "grid_cell"),
    ],
    "ebsd_boundaries": [
        ("ebsd_idx_boundaries_g1", "grain_id1"),
        ("ebsd_idx_boundaries_g2", "grain_id2"),
        ("ebsd_idx_boundaries_mid", "mid_point_x, mid_point_y"),
    ],
}


def ensure_sample_id(conn: duckdb.DuckDBPyConnection, table_name: str) -> dict:
    """确保 *table_name* 的主键列存在且被设为 PRIMARY KEY。"""
    pk_col = PK_COLUMNS.get(table_name, "sample_id")
    info = conn.execute(f"PRAGMA table_info({table_name})").fetchdf()
    cols = info["name"].tolist()
    report = {"table": table_name, "added_pk_col": False, "added_pk": False}

    # 若主键列不存在，则通过临时表重建并加入该列
    if pk_col not in cols:
        existing_cols = info["name"].tolist()
        col_list = ", ".join(f'"{c}"' for c in existing_cols)
        conn.execute(
            f"CREATE TABLE {table_name}_temp AS SELECT rowid AS {pk_col}, {col_list} FROM {table_name}"
        )
        conn.execute(f"DROP TABLE {table_name}")
        conn.execute(f"ALTER TABLE {table_name}_temp RENAME TO {table_name}")
        report["added_pk_col"] = True

    # DuckDB 在主键已存在时会抛出异常
    try:
        conn.execute(f"ALTER TABLE {table_name} ADD PRIMARY KEY ({pk_col})")
        report["added_pk"] = True
    except Exception as exc:
        print(f"  [WARN] Could not add PRIMARY KEY to {table_name}: {exc}")
        print(f"         Falling back to UNIQUE INDEX.")
        try:
            conn.execute(f"CREATE UNIQUE INDEX idx_{table_name}_{pk_col} ON {table_name}({pk_col})")
            report["added_pk"] = True
        except Exception as idx_exc:
            print(f"  [ERROR] UNIQUE INDEX also failed: {idx_exc}")

    return report


def ensure_ebsd_pk(conn: duckdb.DuckDBPyConnection, table_name: str) -> dict:
    """确保 EBSD 表 *table_name* 的主键列存在且被设为 PRIMARY KEY。"""
    pk_col = EBSD_PK_COLUMNS[table_name]
    info = conn.execute(f"PRAGMA table_info({table_name})").fetchdf()
    cols = info["name"].tolist()
    report = {"table": table_name, "added_pk_col": False, "added_pk": False}

    # 若主键列不存在，则通过临时表重建并加入该列
    if pk_col not in cols:
        existing_cols = info["name"].tolist()
        col_list = ", ".join(f'"{c}"' for c in existing_cols)
        conn.execute(
            f'CREATE TABLE {table_name}_temp AS SELECT rowid AS "{pk_col}", {col_list} FROM {table_name}'
        )
        conn.execute(f"DROP TABLE {table_name}")
        conn.execute(f"ALTER TABLE {table_name}_temp RENAME TO {table_name}")
        report["added_pk_col"] = True

    try:
        conn.execute(f'ALTER TABLE {table_name} ADD PRIMARY KEY ("{pk_col}")')
        report["added_pk"] = True
    except Exception as exc:
        print(f"  [WARN] Could not add PRIMARY KEY to {table_name}: {exc}")
        print(f"         Falling back to UNIQUE INDEX.")
        try:
            conn.execute(f'CREATE UNIQUE INDEX idx_{table_name}_{pk_col} ON {table_name}("{pk_col}")')
            report["added_pk"] = True
        except Exception as idx_exc:
            print(f"  [ERROR] UNIQUE INDEX also failed: {idx_exc}")

    return report


def ensure_ebsd_indexes(conn: duckdb.DuckDBPyConnection, table_name: str) -> dict:
    """确保 EBSD 表 *table_name* 的索引存在。返回 report 包含新增索引列表。"""
    report = {"table": table_name, "added_indexes": []}

    try:
        idx_df = conn.execute(f"PRAGMA index_list({table_name})").fetchdf()
        existing_idx = set(idx_df["name"].tolist()) if not idx_df.empty else set()
    except Exception:
        existing_idx = set()

    for idx_name, idx_cols in EBSD_INDEXES.get(table_name, []):
        if idx_name not in existing_idx:
            try:
                conn.execute(f"CREATE INDEX {idx_name} ON {table_name}({idx_cols})")
                report["added_indexes"].append(idx_name)
            except Exception as exc:
                print(f"  [WARN] Could not create index {idx_name} on {table_name}: {exc}")

    return report


def check_consistency(conn: duckdb.DuckDBPyConnection) -> dict:
    """检查主键唯一性及跨表一致性。"""
    counts: dict[str, int] = {}
    min_ids: dict[str, int] = {}
    max_ids: dict[str, int] = {}
    id_sets: dict[str, set] = {}

    # 遍历所有目标表，收集基础统计信息
    for table in TABLES:
        pk_col = PK_COLUMNS.get(table, "sample_id")
        try:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except Exception:
            count = 0
        counts[table] = count

        if count > 0:
            min_id = conn.execute(f"SELECT MIN({pk_col}) FROM {table}").fetchone()[0]
            max_id = conn.execute(f"SELECT MAX({pk_col}) FROM {table}").fetchone()[0]
            distinct_count = conn.execute(
                f"SELECT COUNT(DISTINCT {pk_col}) FROM {table}"
            ).fetchone()[0]
            ids = set(
                row[0]
                for row in conn.execute(f"SELECT {pk_col} FROM {table}").fetchall()
            )
        else:
            min_id = None
            max_id = None
            distinct_count = 0
            ids = set()
        min_ids[table] = min_id
        max_ids[table] = max_id
        id_sets[table] = ids

    ok = True
    messages: list[str] = []
    existing_tables = [t for t in TABLES if counts[t] > 0]

    # 检查各表主键是否唯一
    for table in existing_tables:
        pk_col = PK_COLUMNS.get(table, "sample_id")
        distinct_count = conn.execute(
            f"SELECT COUNT(DISTINCT {pk_col}) FROM {table}"
        ).fetchone()[0]
        if distinct_count != counts[table]:
            ok = False
            messages.append(
                f"  MISMATCH: {table} has duplicate {pk_col} values "
                f"({counts[table]} rows, {distinct_count} distinct)."
            )

    # 检查跨表一致性（EDS_original 不参与交叉检查）
    cross_tables = [t for t in existing_tables if t != "EDS_original"]
    if len(cross_tables) > 1:
        # Features 与 PhysicalDescriptors 的 sample_id 集合应完全一致
        if "Features" in id_sets and "PhysicalDescriptors" in id_sets:
            if id_sets["Features"] != id_sets["PhysicalDescriptors"]:
                ok = False
                messages.append(
                    "  MISMATCH: Features and PhysicalDescriptors do not have identical sample_id sets."
                )

        # merged_data 必须包含 Features 中所有 sample_id
        if "merged_data" in id_sets and "Features" in id_sets:
            if not id_sets["Features"].issubset(id_sets["merged_data"]):
                ok = False
                missing = id_sets["Features"] - id_sets["merged_data"]
                messages.append(
                    f"  MISMATCH: {len(missing)} sample_id(s) in Features are missing from merged_data."
                )

    # 检查 EBSD 表
    for table in EBSD_TABLES:
        try:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except Exception:
            count = 0
        counts[table] = count

        if count == 0:
            messages.append(f"  [WARN] EBSD table '{table}' does not exist or is empty.")
            continue

        pk_col = EBSD_PK_COLUMNS[table]
        distinct_count = conn.execute(
            f'SELECT COUNT(DISTINCT "{pk_col}") FROM {table}'
        ).fetchone()[0]
        if distinct_count != count:
            ok = False
            messages.append(
                f"  MISMATCH: {table} has duplicate {pk_col} values "
                f"({count} rows, {distinct_count} distinct)."
            )

        # 检查索引
        try:
            idx_df = conn.execute(f"PRAGMA index_list({table})").fetchdf()
            existing_idx = set(idx_df["name"].tolist()) if not idx_df.empty else set()
        except Exception:
            existing_idx = set()

        missing_idx = [name for name, _ in EBSD_INDEXES.get(table, []) if name not in existing_idx]
        if missing_idx:
            messages.append(
                f"  [WARN] {table} is missing indexes: {', '.join(missing_idx)}"
            )

    if ok and existing_tables:
        messages.append("  All existing tables have consistent primary key values.")

    return {
        "ok": ok,
        "counts": counts,
        "min_ids": min_ids,
        "max_ids": max_ids,
        "messages": messages,
    }


def print_schema_report(conn: duckdb.DuckDBPyConnection) -> None:
    """为四张目标表及 EBSD 表打印简明的 schema 报告。"""
    print("\nSchema report")
    print("=" * 50)
    for table in TABLES:
        try:
            info = conn.execute(f"PRAGMA table_info({table})").fetchdf()
            cols = info["name"].tolist()
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            has_pk = bool(conn.execute(
                f"""
                SELECT * FROM information_schema.table_constraints
                WHERE table_name = '{table}' AND constraint_type = 'PRIMARY KEY'
                """
            ).fetchdf().shape[0])
            print(f"\nTable: {table}")
            print(f"  Rows    : {count}")
            print(f"  Columns : {', '.join(cols)}")
            pk_col = PK_COLUMNS.get(table, "sample_id")
            print(f"  PK on {pk_col} : {has_pk}")
        except Exception as exc:
            print(f"\nTable: {table}")
            print(f"  Error reading table: {exc}")

    for table in EBSD_TABLES:
        try:
            info = conn.execute(f"PRAGMA table_info({table})").fetchdf()
            cols = info["name"].tolist()
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            has_pk = bool(conn.execute(
                f"""
                SELECT * FROM information_schema.table_constraints
                WHERE table_name = '{table}' AND constraint_type = 'PRIMARY KEY'
                """
            ).fetchdf().shape[0])
            print(f"\nTable: {table}")
            print(f"  Rows    : {count}")
            print(f"  Columns : {', '.join(cols)}")
            pk_col = EBSD_PK_COLUMNS[table]
            print(f"  PK on {pk_col} : {has_pk}")
        except Exception as exc:
            print(f"\nTable: {table}")
            print(f"  Error reading table: {exc}")
    print("=" * 50)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Initialize or repair DuckDB schema for RHEA_Kimi."
    )
    parser.add_argument(
        "--db-path",
        required=True,
        help="Path to DuckDB database file (e.g. ../data/database/test.db).",
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)
    # 检查数据库文件是否存在
    if not db_path.exists():
        print(f"Error: database not found: {db_path}", file=sys.stderr)
        return 1

    with duckdb.connect(str(db_path)) as conn:
        # 获取现有表列表
        tables_df = conn.execute("SHOW TABLES").fetchdf()
        existing = set(tables_df["name"].tolist()) if not tables_df.empty else set()

        reports: list[dict] = []
        for table in TABLES:
            # 跳过不存在的表
            if table not in existing:
                print(f"Skipping '{table}' — table does not exist.")
                continue
            rep = ensure_sample_id(conn, table)
            reports.append(rep)
            action = []
            if rep["added_pk_col"]:
                action.append(f"added {PK_COLUMNS.get(table, 'sample_id')}")
            if rep["added_pk"]:
                action.append("added PRIMARY KEY")
            if not action:
                action.append("no changes")
            print(f"Table '{table}': {', '.join(action)}")

        # EBSD 表检测与修复
        for table in EBSD_TABLES:
            if table not in existing:
                print(f"[WARN] EBSD table '{table}' does not exist — skipping (data must be imported externally).")
                continue
            rep_pk = ensure_ebsd_pk(conn, table)
            rep_idx = ensure_ebsd_indexes(conn, table)
            action = []
            if rep_pk["added_pk_col"]:
                action.append(f"added {EBSD_PK_COLUMNS[table]}")
            if rep_pk["added_pk"]:
                action.append("added PRIMARY KEY")
            if rep_idx["added_indexes"]:
                action.append(f"added indexes: {', '.join(rep_idx['added_indexes'])}")
            if not action:
                action.append("no changes")
            print(f"Table '{table}': {', '.join(action)}")

        # 检查并打印一致性结果
        consistency = check_consistency(conn)
        for msg in consistency["messages"]:
            print(msg)

        print_schema_report(conn)

    return 0 if consistency["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

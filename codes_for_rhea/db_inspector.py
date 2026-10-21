"""交互式 DuckDB 检查器，提供人性化的层级查询流程。

本脚本引导用户分步选择数据库、查看所有表的概览，并交互式地检查表结构及数据。

Usage
-----
启动交互模式（使用默认数据库目录）：

    python db_inspector.py

覆盖数据库目录：

    python db_inspector.py --db-dir /path/to/databases

更改默认每表显示行数：

    python db_inspector.py --limit 20
    python db_inspector.py --db-dir /path/to/databases --limit 20

在任意提示符处按 Ctrl+C 可优雅退出。
"""

import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd


def get_db_files(db_dir: Path) -> list[Path]:
    """返回 *db_dir* 中所有 .db 文件的排序列表。"""
    return sorted(db_dir.glob("*.db"))


def pick_sample(db_dir: Path) -> tuple[str, Path]:
    """列出可用的 .db 文件，让用户通过编号选择一个。

    Returns
    -------
    sample_name : str
        不带扩展名的文件名。
    db_path : Path
        所选数据库的绝对路径或解析后的路径。
    """
    # 检查数据库目录是否存在
    if not db_dir.exists():
        print(f"Database directory does not exist: {db_dir}")
        sys.exit(1)

    db_files = get_db_files(db_dir)
    # 检查是否存在 .db 文件
    if not db_files:
        print(f"No .db files found in: {db_dir}")
        sys.exit(1)

    print("\nAvailable samples:")
    for idx, db_file in enumerate(db_files, start=1):
        print(f"  {idx}. {db_file.stem}")

    # 循环等待用户输入有效编号
    while True:
        try:
            choice = input("Select a sample (number): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            sys.exit(0)

        if not choice:
            continue
        try:
            num = int(choice)
        except ValueError:
            print("  Please enter a valid number.")
            continue

        if num < 1 or num > len(db_files):
            print(f"  Please enter a number between 1 and {len(db_files)}.")
            continue

        selected = db_files[num - 1]
        return selected.stem, selected


def get_table_summary(conn, table_name: str) -> dict:
    """收集 *table_name* 的摘要元数据。

    返回包含以下字段的字典：
        - row_count (int)
        - col_count (int)
        - columns (list[str])
        - pk_columns (list[str])
    """
    info = conn.execute(f"PRAGMA table_info('{table_name}')").fetchdf()
    col_names = info["name"].tolist() if not info.empty else []
    col_count = len(col_names)

    # 查询表的行数
    try:
        row_count = conn.execute(
            f"SELECT COUNT(*) FROM '{table_name}'"
        ).fetchone()[0]
    except Exception:
        row_count = 0

    # 提取主键列
    pk_columns = []
    if not info.empty:
        pk_columns = info.loc[info["pk"] == 1, "name"].tolist()

    return {
        "row_count": row_count,
        "col_count": col_count,
        "columns": col_names,
        "pk_columns": pk_columns,
    }


def list_tables(conn) -> list[str]:
    """返回已连接数据库中的表名列表。

    通过 DuckDB 的 ``SHOW TABLES`` 动态获取，因此所有表（包括 EBSD 相关的
    ``ebsd_pixels``、``ebsd_grains``、``ebsd_boundaries``、``ebsd_meta``）
    都会被自动识别，无需硬编码白名单。
    """
    tables_df = conn.execute("SHOW TABLES").fetchdf()
    if tables_df.empty:
        return []
    return tables_df["name"].tolist()


def show_table_overview(conn, table_names: list[str]) -> None:
    """打印每张表的编号菜单摘要。"""
    print("\nTables in database:")
    for idx, name in enumerate(table_names, start=1):
        summary = get_table_summary(conn, name)
        pk_cols = summary["pk_columns"]
        pk_note = f"  PK: {', '.join(pk_cols)}" if pk_cols else "  PK: none"
        cols_display = ", ".join(summary["columns"])
        # 截断过长的列名显示
        if len(cols_display) > 50:
            cols_display = cols_display[:47] + "..."
        print(
            f"  {idx}. {name:<25} "
            f"({summary['row_count']} rows, {summary['col_count']} cols)"
            f"{pk_note}"
        )
        print(f"      Columns: {cols_display}")


def inspect_table(conn, table_name: str, limit: int) -> None:
    """打印 *table_name* 的详细列元数据以及前 *limit* 行数据。"""
    print(f"\nTable: {table_name}")

    # 获取表结构信息
    columns = conn.execute(f"PRAGMA table_info('{table_name}')").fetchdf()
    if columns.empty:
        print("  (no columns found)")
        return

    print("Columns:")
    display_cols = columns[["name", "type", "notnull", "pk"]]
    print(display_cols.to_string(index=False))

    # 查询前 limit 行数据
    df = conn.execute(f"SELECT * FROM '{table_name}' LIMIT {limit}").fetchdf()
    if df.empty:
        print("\nNo data rows available.")
    else:
        print(f"\nFirst {len(df)} row(s):")
        # 使用 to_string 避免宽 DataFrame 被默认截断
        print(df.to_string(index=True))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive DuckDB inspector with hierarchical query flow."
    )
    parser.add_argument(
        "--db-dir",
        default="../data/database",
        help="Directory containing DuckDB database files for different samples. "
             "(default: ../data/database)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Default number of rows to display when inspecting a table. "
             "(default: 10)",
    )
    args = parser.parse_args()

    db_dir = Path(args.db_dir)

    # 步骤 1：选择一个 sample
    sample_name, db_path = pick_sample(db_dir)
    print(f"\nConnected to: {db_path.as_posix()}")

    with duckdb.connect(str(db_path)) as conn:
        # 步骤 2：展示表概览
        table_names = list_tables(conn)
        if not table_names:
            print("This database contains no tables.")
            sys.exit(0)

        show_table_overview(conn, table_names)

        # 步骤 3：交互式查询循环
        while True:
            try:
                choice = input(
                    "\nEnter table number to inspect, or 'q' to quit: "
                ).strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if choice.lower() in {"q", "quit", "exit"}:
                print("Goodbye!")
                break

            if not choice:
                continue

            try:
                num = int(choice)
            except ValueError:
                print("  Please enter a valid table number or 'q'.")
                continue

            if num < 1 or num > len(table_names):
                print(f"  Please enter a number between 1 and {len(table_names)}.")
                continue

            inspect_table(conn, table_names[num - 1], args.limit)


if __name__ == "__main__":
    main()

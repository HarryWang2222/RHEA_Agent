#!/usr/bin/env python3
"""验证 EBSD 数据库导入结果 (DuckDB)"""

import argparse
import duckdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", required=True)
    args = parser.parse_args()

    conn = duckdb.connect(args.db_path)

    print("=" * 60)
    print("1. EBSD 表存在性检查")
    print("=" * 60)
    tables_df = conn.execute("SHOW TABLES").fetchdf()
    existing = set(tables_df["name"].tolist()) if not tables_df.empty else set()
    expected_tables = {"ebsd_pixels", "ebsd_grains", "ebsd_boundaries", "ebsd_meta"}
    found = expected_tables & existing
    print(f"发现的表: {sorted(found)}")
    print(f"期望的表: {sorted(expected_tables)}")
    if expected_tables.issubset(existing):
        print("  [OK] 4 张 EBSD 表全部存在")
    else:
        print(f"  [MISSING] 缺失: {expected_tables - existing}")

    print()
    print("=" * 60)
    print("2. 各表行数")
    print("=" * 60)
    for tbl in sorted(expected_tables):
        cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        print(f"  {tbl:20s}: {cnt:>10,}")

    print()
    print("=" * 60)
    print("3. is_boundary 统计")
    print("=" * 60)
    total = conn.execute("SELECT COUNT(*) FROM ebsd_pixels").fetchone()[0]
    boundary_cnt = conn.execute("SELECT COUNT(*) FROM ebsd_pixels WHERE is_boundary = 1").fetchone()[0]
    non_boundary_cnt = conn.execute("SELECT COUNT(*) FROM ebsd_pixels WHERE is_boundary = 0").fetchone()[0]
    null_cnt = conn.execute("SELECT COUNT(*) FROM ebsd_pixels WHERE is_boundary IS NULL").fetchone()[0]
    print(f"  总像素数         : {total:>10,}")
    print(f"  is_boundary=1    : {boundary_cnt:>10,}  ({boundary_cnt/total*100:.2f}%)")
    print(f"  is_boundary=0    : {non_boundary_cnt:>10,}  ({non_boundary_cnt/total*100:.2f}%)")
    print(f"  is_boundary=NULL : {null_cnt:>10,}")

    print()
    print("=" * 60)
    print("4. ebsd_meta key-value 对")
    print("=" * 60)
    for k, v in conn.execute("SELECT key, value FROM ebsd_meta ORDER BY key").fetchall():
        print(f"  {k:25s}: {v}")

    print()
    print("=" * 60)
    print("5. 索引检查")
    print("=" * 60)
    for tbl in sorted(expected_tables):
        try:
            idx_df = conn.execute(f"PRAGMA index_list({tbl})").fetchdf()
            indexes = idx_df["name"].tolist() if not idx_df.empty else []
        except Exception:
            indexes = []
        print(f"  {tbl}: {len(indexes)} 个索引")
        for idx_name in indexes:
            print(f"    - {idx_name}")

    print()
    print("=" * 60)
    print("6. 抽样前 5 行")
    print("=" * 60)

    print("\n--- ebsd_pixels (前 5 行) ---")
    df = conn.execute("SELECT * FROM ebsd_pixels LIMIT 5").fetchdf()
    print(df.to_string(index=False))

    print("\n--- ebsd_grains (前 5 行) ---")
    df = conn.execute("SELECT * FROM ebsd_grains LIMIT 5").fetchdf()
    print(df.to_string(index=False))

    print("\n--- ebsd_boundaries (前 5 行) ---")
    df = conn.execute("SELECT * FROM ebsd_boundaries LIMIT 5").fetchdf()
    print(df.to_string(index=False))

    print()
    print("=" * 60)
    print("7. 边界情况检查")
    print("=" * 60)
    grain_0 = conn.execute("SELECT COUNT(*) FROM ebsd_pixels WHERE grain_id = 0").fetchone()[0]
    print(f"  grain_id = 0 的像素数: {grain_0:,}")

    print("\n  各 phase 像素分布:")
    for phase, cnt in conn.execute(
        "SELECT phase, COUNT(*) FROM ebsd_pixels GROUP BY phase ORDER BY phase"
    ).fetchall():
        print(f"    phase={phase}: {cnt:>10,}  ({cnt/total*100:.2f}%)")

    print()
    print("=" * 60)
    print("8. 边界像素 grain_id / phase 分布（辅助分析 is_boundary 比例）")
    print("=" * 60)
    print("  边界像素最多的 10 个 grain_id:")
    for gid, cnt in conn.execute("""
        SELECT grain_id, COUNT(*) FROM ebsd_pixels
        WHERE is_boundary = 1 GROUP BY grain_id ORDER BY COUNT(*) DESC LIMIT 10
    """).fetchall():
        print(f"    grain_id={gid}: {cnt}")

    # 分析边界像素中 grain_id = -1 的数量（网格边缘填充）
    boundary_minus1 = conn.execute(
        "SELECT COUNT(*) FROM ebsd_pixels WHERE is_boundary = 1 AND grain_id = -1"
    ).fetchone()[0]
    print(f"\n  边界像素中 grain_id = -1（边缘填充）的数量: {boundary_minus1:,}")
    if boundary_minus1 > 0:
        print(f"  占边界像素比例: {boundary_minus1/boundary_cnt*100:.2f}%")

    conn.close()
    print("\n验证完成。")


if __name__ == "__main__":
    main()

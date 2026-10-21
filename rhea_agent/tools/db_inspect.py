"""db_inspect 工具：DuckDB 只读检查（表清单、行数、列、主键、抽样行数）。
原生实现（非子进程），始终以 read_only 打开，无任何写副作用。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
from pydantic import Field

from rhea_agent.runtime.guards import check_read_path, register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.tools.base import BaseToolParams, cli_main, execute

TOOL_NAME = "db_inspect"
VERSION = "1.0.0"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=300, max_retries=1))


class DbInspectParams(BaseToolParams):
    """db_inspect 入参。"""

    db_path: str = Field(default="data/database/ufh1.db", description="DuckDB 路径（只读打开）")


def _work(params: DbInspectParams) -> ToolResult:
    t0 = time.monotonic()
    db = check_read_path(params.db_path)
    if not db.exists():
        raise FileNotFoundError(f"数据库不存在: {params.db_path}")

    tables_info = []
    with duckdb.connect(str(db), read_only=True) as conn:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        for t in tables:
            info = conn.execute(f'PRAGMA table_info("{t}")').fetchdf()
            count = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            has_pk = bool(conn.execute(
                "SELECT COUNT(*) FROM information_schema.table_constraints "
                f"WHERE table_name = '{t}' AND constraint_type = 'PRIMARY KEY'"
            ).fetchone()[0])
            tables_info.append({"table": t, "rows": count,
                                "columns": info["name"].tolist(),
                                "has_primary_key": has_pk})
    metrics = {"db_path": str(Path(params.db_path)), "table_count": len(tables),
               "tables": tables_info,
               "total_rows": sum(ti["rows"] for ti in tables_info)}
    status = ToolStatus.PASS if tables else ToolStatus.WARNING
    return ToolResult(tool_name=TOOL_NAME, version=VERSION, status=status,
                      qc_metrics=metrics, duration_s=time.monotonic() - t0)


def run(params: DbInspectParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.db_inspect --help"""
    return cli_main(
        TOOL_NAME, VERSION, DbInspectParams, run,
        description="只读检查 DuckDB 数据库：列出全部表、行数、列清单与主键约束。无任何写操作。",
        epilog="""调用示例:
  python -m rhea_agent.tools.db_inspect
  python -m rhea_agent.tools.db_inspect --db-path tmp/run_val01/root/data/database/UFH1.db
""",
        extra_args=[
            (("--db-path",), dict(default="data/database/ufh1.db", help="DuckDB 路径（默认 data/database/ufh1.db，只读）"), "db_path"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

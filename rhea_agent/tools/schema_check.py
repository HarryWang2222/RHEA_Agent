"""schema_check 工具：DuckDB schema 与跨表一致性只读检查。

复用 codes_for_rhea/init_schema.py 的 check_consistency（纯 SELECT）逻辑，
以 read_only 连接运行，不做任何修复/写入。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from pydantic import Field

from rhea_agent.runtime.guards import check_read_path, register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.tools import qc
from rhea_agent.tools.base import BaseToolParams, cli_main, execute

TOOL_NAME = "schema_check"
VERSION = "1.0.0"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=300, max_retries=1))


class SchemaCheckParams(BaseToolParams):
    """schema_check 入参。"""

    db_path: str = Field(default="data/database/ufh1.db", description="DuckDB 路径（只读打开）")


def _work(params: SchemaCheckParams) -> ToolResult:
    t0 = time.monotonic()
    db = check_read_path(params.db_path)
    if not db.exists():
        raise FileNotFoundError(f"数据库不存在: {params.db_path}")

    report = qc.sample_id_consistency(db)
    metrics = {"db_path": str(Path(params.db_path)),
               "consistent": report["ok"],
               "table_counts": report["counts"],
               "messages": report["messages"]}
    status = ToolStatus.PASS if report["ok"] else ToolStatus.FAIL
    warnings = [m for m in report["messages"] if "[WARN]" in m]
    if status == ToolStatus.PASS and warnings:
        status = ToolStatus.WARNING
    return ToolResult(tool_name=TOOL_NAME, version=VERSION, status=status,
                      qc_metrics=metrics, duration_s=time.monotonic() - t0)


def run(params: SchemaCheckParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.schema_check --help"""
    return cli_main(
        TOOL_NAME, VERSION, SchemaCheckParams, run,
        description="只读检查 DuckDB schema 一致性：主键唯一性、Features/PhysicalDescriptors sample_id 集合一致、merged_data 覆盖、EBSD 表索引。不修复。",
        epilog="""调用示例:
  python -m rhea_agent.tools.schema_check
  python -m rhea_agent.tools.schema_check --db-path tmp/ufh1_work.db
""",
        extra_args=[
            (("--db-path",), dict(default="data/database/ufh1.db", help="DuckDB 路径（默认 data/database/ufh1.db，只读）"), "db_path"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

"""ebsd_import 工具：MTEX HDF5 → DuckDB EBSD 四表（ebsd_pixels/grains/boundaries/meta）。
包装 codes_for_rhea/ebsd_importer.py（argparse CLI，子进程，零改动）。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from pydantic import Field

from rhea_agent.runtime.audit import PROJECT_ROOT
from rhea_agent.runtime.guards import check_read_path, get_tool_spec, register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.tools import qc
from rhea_agent.tools._ebsd_common import check_target_db
from rhea_agent.tools.base import (
    BaseToolParams, CODES_DIR, cli_main, execute, rel_artifact,
)
from rhea_agent.runtime.runner import run_script

TOOL_NAME = "ebsd_import"
VERSION = "1.0.0"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=3600, max_retries=0,
                       writes=("<db_path>",)))


class EbsdImportParams(BaseToolParams):
    """ebsd_import 入参。"""

    db_path: str = Field(description="目标 DuckDB 路径（建议 tmp/ 下副本；正式库需 --allow-production）")
    h5_path: str | None = Field(default=None, description="MTEX HDF5 路径，缺省 data/EBSD/<sample>.h5（只读）")
    sample: str | None = Field(default=None, description="样品名，缺省读 config.json active_sample")
    cell_size_multiplier: float = Field(default=10.0, description="grid_cell 分桶倍数，默认 10.0")


def _work(params: EbsdImportParams) -> ToolResult:
    t0 = time.monotonic()
    if str(CODES_DIR) not in sys.path:
        sys.path.insert(0, str(CODES_DIR))
    from config_loader import get_active_sample_name

    sample = params.sample or get_active_sample_name()
    db = check_target_db(params.db_path, params.allow_production)
    h5 = Path(params.h5_path) if params.h5_path else \
        PROJECT_ROOT / "data" / "EBSD" / f"{sample}.h5"
    check_read_path(h5)
    if not h5.exists():
        raise FileNotFoundError(f"EBSD HDF5 不存在: {h5}")
    if not db.exists():
        raise FileNotFoundError(f"目标数据库不存在: {db}")

    args = ["--db-path", str(db), "--h5-path", str(h5), "--sample", sample,
            "--cell-size-multiplier", str(params.cell_size_multiplier)]
    timeout = params.timeout_s or get_tool_spec(TOOL_NAME).timeout_s
    outcome = run_script("ebsd_importer.py", cwd=CODES_DIR, args=args,
                         timeout_s=timeout)

    counts = qc.table_row_counts(db)
    ebsd_counts = {t: counts.get(t, 0) for t in
                   ("ebsd_pixels", "ebsd_grains", "ebsd_boundaries", "ebsd_meta")}
    status = ToolStatus.PASS if ebsd_counts["ebsd_pixels"] > 0 else ToolStatus.FAIL
    qc_metrics = {"script": "ebsd_importer.py", "ebsd_table_rows": ebsd_counts,
                  "script_duration_s": round(outcome.duration_s, 2)}
    return ToolResult(tool_name=TOOL_NAME, version=VERSION, status=status,
                      qc_metrics=qc_metrics, artifacts=[rel_artifact(db)],
                      duration_s=time.monotonic() - t0)


def run(params: EbsdImportParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.ebsd_import --help"""
    return cli_main(
        TOOL_NAME, VERSION, EbsdImportParams, run,
        description="将 MTEX 处理后的 EBSD HDF5 导入 DuckDB，创建 ebsd_pixels/grains/boundaries/meta 四表与索引。",
        epilog="""调用示例:
  # 先备份正式库再导入副本（推荐）
  cp data/database/ufh1.db tmp/ufh1_work.db
  python -m rhea_agent.tools.ebsd_import --db-path tmp/ufh1_work.db --run-id val01

  # 导入正式库（需人工确认）
  python -m rhea_agent.tools.ebsd_import --db-path data/database/ufh1.db --allow-production
""",
        extra_args=[
            (("--db-path",), dict(required=True, help="目标 DuckDB 路径（tmp/ 副本或 --allow-production 后的正式库）"), "db_path"),
            (("--h5-path",), dict(default=None, help="MTEX HDF5 路径（默认 data/EBSD/<sample>.h5，只读）"), "h5_path"),
            (("--sample",), dict(default=None, help="样品名（默认 active_sample）"), "sample"),
            (("--cell-size-multiplier",), dict(type=float, default=None, help="grid_cell 分桶倍数（默认 10.0）"), "cell_size_multiplier"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

"""calc_descriptors 工具：流水线 Step 6（20 个物理描述符 → PhysicalDescriptors 表）。
包装 codes_for_rhea/calc_db_descriptors.py（子进程，零改动）。
"""

from __future__ import annotations

import sys

from pydantic import Field

from rhea_agent.runtime.guards import register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.tools import qc
from rhea_agent.tools._pipeline import run_pipeline_tool
from rhea_agent.tools.base import BaseToolParams, cli_main, execute, rel_artifact

TOOL_NAME = "calc_descriptors"
VERSION = "1.0.0"
SCRIPT = "calc_db_descriptors.py"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=1800, max_retries=1,
                       writes=("data/database/",)))


class CalcDescriptorsParams(BaseToolParams):
    """calc_descriptors 入参。"""

    sample: str | None = Field(default=None, description="样品名，缺省读 configs/config.json 的 active_sample")


def _qc(root, sample):
    db = root / "data" / "database" / f"{sample}.db"
    if not db.exists():
        return {"db_exists": False}, ToolStatus.FAIL
    counts = qc.table_row_counts(db)
    n_desc = counts.get("PhysicalDescriptors", 0)
    n_feat = counts.get("Features", 0)
    metrics: dict = {"table_rows": {"PhysicalDescriptors": n_desc, "Features": n_feat},
                     "row_count_match_features": n_desc == n_feat}
    status = ToolStatus.PASS
    if n_desc == 0:
        status = ToolStatus.FAIL
    elif n_desc != n_feat:
        status = ToolStatus.FAIL  # 与 Features 行数不一致会破坏下游 join
        metrics["mismatch"] = "PhysicalDescriptors 行数与 Features 不一致"
    else:
        consistency = qc.sample_id_consistency(db)
        metrics["sample_id_consistency_ok"] = consistency["ok"]
        if not consistency["ok"]:
            status = ToolStatus.FAIL
        metrics["consistency_messages"] = consistency["messages"][:10]
    return metrics, status


def _artifacts(root, sample):
    rels = (f"data/database/{sample}_descriptors.parquet", f"data/database/{sample}.db")
    return [rel_artifact(root / r) for r in rels]


def _work(params: CalcDescriptorsParams) -> ToolResult:
    return run_pipeline_tool(TOOL_NAME, VERSION, SCRIPT, params, _qc, _artifacts)


def run(params: CalcDescriptorsParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.calc_descriptors --help"""
    return cli_main(
        TOOL_NAME, VERSION, CalcDescriptorsParams, run,
        description="从 Features 表原子百分比计算 20 个物理描述符，写 PhysicalDescriptors 表（Step 6）。",
        epilog="""调用示例:
  python -m rhea_agent.tools.calc_descriptors --run-id val01
  python -m rhea_agent.tools.calc_descriptors --mode production --allow-production
""",
        extra_args=[
            (("--sample",), dict(default=None, help="样品名（默认读 config.json active_sample）"), "sample"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

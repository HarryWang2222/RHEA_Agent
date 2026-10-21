"""nanoind_eds_merge 工具：流水线 Steps 2–4（相对坐标系 + EDS 处理 + KNN 融合 +
merged_data / EDS_original 写库）。

UFH1 走 spd + unmix_zaf 路径（GB 级谱图解混），耗时长，默认超时 7200 s。
包装 codes_for_rhea/NanoInd_EDS_merge.py（模块级脚本，子进程运行，零改动）。
"""

from __future__ import annotations

import sys

from pydantic import Field

from rhea_agent.runtime.guards import register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.tools import qc
from rhea_agent.tools._pipeline import run_pipeline_tool
from rhea_agent.tools.base import BaseToolParams, cli_main, execute

TOOL_NAME = "nanoind_eds_merge"
VERSION = "1.0.0"
SCRIPT = "NanoInd_EDS_merge.py"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=7200, max_retries=0,
                       writes=("output/database/", "cache/")))


class NanoindEdsMergeParams(BaseToolParams):
    """nanoind_eds_merge 入参（配置全部来自 configs/config.json，脚本无参数）。"""

    sample: str | None = Field(default=None, description="样品名，缺省读 configs/config.json 的 active_sample")


def _qc(root, sample):
    db = root / "data" / "database" / f"{sample}.db"
    metrics: dict = {}
    if not db.exists():
        return {"db_exists": False}, ToolStatus.FAIL
    counts = qc.table_row_counts(db)
    metrics["db_exists"] = True
    metrics["table_rows"] = {k: counts.get(k) for k in ("merged_data", "EDS_original")}
    n = counts.get("merged_data", 0)
    status = ToolStatus.PASS if n > 0 else ToolStatus.FAIL
    if n:
        nan = qc.nan_ratios(db, "merged_data", ["HF", "NB", "TA", "TI", "ZR", "H", "M"])
        metrics["merged_data_nan_ratio"] = nan
        status = ToolStatus(qc.rollup_status(status.value, qc.nan_ratio_status(nan)).value)
    return metrics, status


def _artifacts(root, sample):
    from rhea_agent.tools.base import rel_artifact
    rels = (
        f"data/NanoInd/{sample}_mech/NanoMech_relative.parquet",
        f"data/EDS/{sample}_rel/EDS_Relative_Data.parquet",
        f"data/EDS/{sample}_rel/EDS_Relative_Data_atpct.parquet",
        f"output/database/Merged_Data_{sample}.parquet",
        f"data/database/{sample}.db",
    )
    return [rel_artifact(root / r) for r in rels]


def _work(params: NanoindEdsMergeParams) -> ToolResult:
    return run_pipeline_tool(TOOL_NAME, VERSION, SCRIPT, params, _qc, _artifacts)


def run(params: NanoindEdsMergeParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.nanoind_eds_merge --help"""
    return cli_main(
        TOOL_NAME, VERSION, NanoindEdsMergeParams, run,
        description=("执行 NanoInd+EDS 融合流水线（Steps 2–4）：相对坐标系、EDS spd/csv 读取、"
                     "KNN 匹配，写 merged_data 与 EDS_original 表。UFH1 的 spd+unmix_zaf 路径耗时可达数十分钟。"),
        epilog="""调用示例:
  # 影子模式（默认）：在 tmp/run_<run_id>/root 副本数据库上重跑，正式数据不受影响
  python -m rhea_agent.tools.nanoind_eds_merge --run-id val01 --timeout-s 7200

  # 生产模式（写正式 ufh1.db，需人工确认标志）
  python -m rhea_agent.tools.nanoind_eds_merge --mode production --allow-production
""",
        extra_args=[
            (("--sample",), dict(default=None, help="样品名（默认读 config.json active_sample=UFH1）"), "sample"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

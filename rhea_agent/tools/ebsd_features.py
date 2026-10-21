"""ebsd_features 工具：逐压痕点 EBSD 结构特征 → EBSDFeatures 表。
包装 codes_for_rhea/calc_ebsd_features.py（子进程，零改动）。须先运行 ebsd_alignment。
"""

from __future__ import annotations

import sys
import time

from pydantic import Field

from rhea_agent.runtime.guards import get_tool_spec, register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.runtime.runner import run_script
from rhea_agent.tools import qc
from rhea_agent.tools._ebsd_common import check_target_db
from rhea_agent.tools.base import (
    BaseToolParams, CODES_DIR, cli_main, execute, rel_artifact,
)

TOOL_NAME = "ebsd_features"
VERSION = "1.0.0"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=3600, max_retries=1,
                       writes=("<db_path>",)))


class EbsdFeaturesParams(BaseToolParams):
    """ebsd_features 入参（提取参数来自 config.json samples.<name>.ebsd_features）。"""

    db_path: str = Field(description="目标 DuckDB 路径（tmp/ 副本，或 --allow-production 的正式库）")
    sample: str | None = Field(default=None, description="样品名，缺省读 config.json active_sample")


def _work(params: EbsdFeaturesParams) -> ToolResult:
    t0 = time.monotonic()
    if str(CODES_DIR) not in sys.path:
        sys.path.insert(0, str(CODES_DIR))
    from config_loader import get_active_sample_name

    sample = params.sample or get_active_sample_name()
    db = check_target_db(params.db_path, params.allow_production)
    if not db.exists():
        raise FileNotFoundError(f"目标数据库不存在: {db}")

    outcome = run_script("calc_ebsd_features.py", cwd=CODES_DIR,
                         args=["--db-path", str(db), "--sample", sample],
                         timeout_s=params.timeout_s or get_tool_spec('ebsd_features').timeout_s)

    counts = qc.table_row_counts(db)
    n_ebsd = counts.get("EBSDFeatures", 0)
    n_feat = counts.get("Features", 0)
    md = qc.match_distance_summary(db)
    metrics = {"script": "calc_ebsd_features.py",
               "EBSDFeatures_rows": n_ebsd, "Features_rows": n_feat,
               "row_count_match_features": n_ebsd == n_feat,
               "match_distance": md,
               "script_duration_s": round(outcome.duration_s, 2)}
    statuses = [ToolStatus.PASS.value]
    if n_ebsd == 0 or n_ebsd != n_feat:
        statuses.append(ToolStatus.FAIL.value)
    statuses.append(md.get("status", ToolStatus.WARNING.value))
    status = qc.rollup_status(*statuses)
    parquet = db.parent / f"{sample.lower()}_ebsd_features.parquet"
    artifacts = [rel_artifact(db)] + ([rel_artifact(parquet)] if parquet.exists() else [])
    return ToolResult(tool_name=TOOL_NAME, version=VERSION, status=status,
                      qc_metrics=metrics, artifacts=artifacts,
                      duration_s=time.monotonic() - t0)


def run(params: EbsdFeaturesParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.ebsd_features --help"""
    return cli_main(
        TOOL_NAME, VERSION, EbsdFeaturesParams, run,
        description="为每个压痕点提取 EBSD 结构特征（取向四元数 ori_q0..q3、match_distance_um 等），写 EBSDFeatures 表。须先运行 ebsd_alignment。",
        epilog="""调用示例:
  python -m rhea_agent.tools.ebsd_features --db-path tmp/ufh1_work.db --run-id val01
""",
        extra_args=[
            (("--db-path",), dict(required=True, help="目标 DuckDB 路径"), "db_path"),
            (("--sample",), dict(default=None, help="样品名（默认 active_sample）"), "sample"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

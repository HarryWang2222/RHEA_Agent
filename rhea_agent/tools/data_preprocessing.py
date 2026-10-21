"""data_preprocessing 工具：流水线 Step 5（成分归一化 at.%/wt.%、H/M、NaN 清洗、
Features 写库、PCA 图）。包装 codes_for_rhea/Data_preprocessing.py（子进程，零改动）。
"""

from __future__ import annotations

import sys

from pydantic import Field

from rhea_agent.runtime.guards import register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.tools import qc
from rhea_agent.tools._pipeline import run_pipeline_tool
from rhea_agent.tools.base import BaseToolParams, cli_main, execute, rel_artifact

TOOL_NAME = "data_preprocessing"
VERSION = "1.0.0"
SCRIPT = "Data_preprocessing.py"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=1800, max_retries=1,
                       writes=("data/database/", "output/figure/")))

ELEMENT_COLS = ["HF", "NB", "TA", "TI", "ZR"]


class DataPreprocessingParams(BaseToolParams):
    """data_preprocessing 入参（超参来自 configs/config.json pipeline 块）。"""

    sample: str | None = Field(default=None, description="样品名，缺省读 configs/config.json 的 active_sample")


def _qc(root, sample):
    db = root / "data" / "database" / f"{sample}.db"
    if not db.exists():
        return {"db_exists": False}, ToolStatus.FAIL
    counts = qc.table_row_counts(db)
    metrics: dict = {"table_rows": {k: counts.get(k) for k in ("merged_data", "Features")}}
    n_feat = counts.get("Features", 0)
    n_merged = counts.get("merged_data", 0)
    metrics["features_vs_merged_rows"] = {"features": n_feat, "merged_data": n_merged}
    status = ToolStatus.PASS if n_feat > 0 else ToolStatus.FAIL
    if n_feat:
        nan = qc.nan_ratios(db, "Features", ELEMENT_COLS + ["H", "M", "H/M"])
        metrics["features_nan_ratio"] = nan
        status = ToolStatus(qc.rollup_status(status.value, qc.nan_ratio_status(nan)).value)
    return metrics, status


def _artifacts(root, sample):
    rels = (
        f"data/database/{sample}_features.parquet",
        f"data/database/{sample}_processed.csv",
        "output/figure/composition_space.png",
        f"data/database/{sample}.db",
    )
    return [rel_artifact(root / r) for r in rels]


def _work(params: DataPreprocessingParams) -> ToolResult:
    return run_pipeline_tool(TOOL_NAME, VERSION, SCRIPT, params, _qc, _artifacts)


def run(params: DataPreprocessingParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.data_preprocessing --help"""
    return cli_main(
        TOOL_NAME, VERSION, DataPreprocessingParams, run,
        description="成分归一化（at.%/wt.%）、H/M 计算、NaN 清洗，写 Features 表并输出 PCA 图（Step 5）。",
        epilog="""调用示例:
  # 影子模式（默认）在 tmp 副本库上运行
  python -m rhea_agent.tools.data_preprocessing --run-id val01

  # 生产模式（写正式 ufh1.db，需人工确认）
  python -m rhea_agent.tools.data_preprocessing --mode production --allow-production
""",
        extra_args=[
            (("--sample",), dict(default=None, help="样品名（默认读 config.json active_sample）"), "sample"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

"""ebsd_alignment 工具：EBSD 相对坐标配准 + IPF 可视化。
包装 codes_for_rhea/ebsd_alignment.py（子进程，零改动）。须先运行 ebsd_import。
"""

from __future__ import annotations

import sys
import time

from pydantic import Field

from rhea_agent.runtime.guards import get_tool_spec, register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.runtime.runner import run_script
from rhea_agent.tools._ebsd_common import check_target_db
from rhea_agent.tools.base import (
    BaseToolParams, CODES_DIR, cli_main, execute, rel_artifact,
)
import duckdb

TOOL_NAME = "ebsd_alignment"
VERSION = "1.0.0"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=3600, max_retries=1,
                       writes=("<db_path>", "output/figure/")))


class EbsdAlignmentParams(BaseToolParams):
    """ebsd_alignment 入参（参考点/翻转来自 config.json samples.<name>.ebsd_alignment）。"""

    db_path: str = Field(description="目标 DuckDB 路径（tmp/ 副本，或 --allow-production 的正式库）")
    sample: str | None = Field(default=None, description="样品名，缺省读 config.json active_sample")
    plot: bool = Field(default=True, description="是否输出 IPF 配准校验图（默认 true）")


def _work(params: EbsdAlignmentParams) -> ToolResult:
    t0 = time.monotonic()
    if str(CODES_DIR) not in sys.path:
        sys.path.insert(0, str(CODES_DIR))
    from config_loader import get_active_sample_name

    sample = params.sample or get_active_sample_name()
    db = check_target_db(params.db_path, params.allow_production)
    if not db.exists():
        raise FileNotFoundError(f"目标数据库不存在: {db}")

    args = ["--db-path", str(db), "--sample", sample,
            "--plot" if params.plot else "--no-plot"]
    outcome = run_script("ebsd_alignment.py", cwd=CODES_DIR, args=args,
                         timeout_s=params.timeout_s or get_tool_spec('ebsd_alignment').timeout_s)

    with duckdb.connect(str(db), read_only=True) as conn:
        n_rel = conn.execute(
            "SELECT COUNT(*) FROM ebsd_pixels WHERE rel_x IS NOT NULL").fetchone()[0]
        n_all = conn.execute("SELECT COUNT(*) FROM ebsd_pixels").fetchone()[0]
    coverage = n_rel / n_all if n_all else 0.0
    metrics = {"script": "ebsd_alignment.py", "pixels_total": n_all,
               "pixels_with_rel": n_rel, "rel_coverage": coverage,
               "script_duration_s": round(outcome.duration_s, 2)}
    status = ToolStatus.PASS if coverage > 0.99 else (
        ToolStatus.WARNING if coverage > 0.9 else ToolStatus.FAIL)
    fig = PROJECT_ROOT_FIG(sample)
    artifacts = [rel_artifact(db)] + ([rel_artifact(fig)] if fig.exists() else [])
    return ToolResult(tool_name=TOOL_NAME, version=VERSION, status=status,
                      qc_metrics=metrics, artifacts=artifacts,
                      duration_s=time.monotonic() - t0)


def PROJECT_ROOT_FIG(sample: str):
    from rhea_agent.runtime.audit import PROJECT_ROOT
    return PROJECT_ROOT / "output" / "figure" / f"EBSD_alignment_{sample}.png"


def run(params: EbsdAlignmentParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.ebsd_alignment --help"""
    return cli_main(
        TOOL_NAME, VERSION, EbsdAlignmentParams, run,
        description="EBSD 相对坐标配准（PCA 拟合坐标系 + rel_x/rel_y 写库）并输出 IPF 校验图。须先运行 ebsd_import。",
        epilog="""调用示例:
  python -m rhea_agent.tools.ebsd_alignment --db-path tmp/ufh1_work.db --run-id val01
  python -m rhea_agent.tools.ebsd_alignment --db-path tmp/ufh1_work.db --no-plot
""",
        extra_args=[
            (("--db-path",), dict(required=True, help="目标 DuckDB 路径"), "db_path"),
            (("--sample",), dict(default=None, help="样品名（默认 active_sample）"), "sample"),
            (("--no-plot",), dict(action="store_false", default=None,
                                  help="不生成 IPF 配准校验图"), "plot"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

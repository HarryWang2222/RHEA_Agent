"""indent_processing 工具：NanoInd 原始 .txt → NanoMech.csv（流水线 Step 1）。

包装 codes_for_rhea/IndentData_processing.extract_mechanical_properties（import 复用，
算法零改动）；写文件逻辑复刻其 __main__ 块行为。
"""

from __future__ import annotations

import shutil
import sys
import time

from pydantic import Field

from rhea_agent.runtime.audit import PROJECT_ROOT
from rhea_agent.runtime.guards import register_tool, ToolSpec
from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.tools import qc
from rhea_agent.tools.base import (
    BaseToolParams, CODES_DIR, cli_main, execute, rel_artifact, resolve_runroot,
)

TOOL_NAME = "indent_processing"
VERSION = "1.0.0"
register_tool(ToolSpec(TOOL_NAME, VERSION, timeout_s=1800, max_retries=1,
                       writes=("output/IndentData/",)))


class IndentProcessingParams(BaseToolParams):
    """indent_processing 入参。默认值与原脚本 __main__ 块一致。"""

    sample: str | None = Field(default=None, description="样品名，缺省读 configs/config.json 的 active_sample")
    contact_depth_min: float = Field(default=0.04, description="有效 Contact Depth 下限（µm），默认 0.04")
    contact_depth_max: float = Field(default=0.09, description="有效 Contact Depth 上限（µm），默认 0.09")
    load_drop_threshold: int = Field(default=1, description="Load drop 判定所需连续下降点数，默认 1")


def _work(params: IndentProcessingParams) -> ToolResult:
    t0 = time.monotonic()
    if str(CODES_DIR) not in sys.path:
        sys.path.insert(0, str(CODES_DIR))
    from config_loader import get_active_sample_name
    from IndentData_processing import extract_mechanical_properties

    sample = params.sample or get_active_sample_name()
    root = resolve_runroot(params, sample)

    raw_dir = PROJECT_ROOT / "data" / "NanoInd" / sample  # 只读原始数据
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"原始 NanoInd 目录不存在: data/NanoInd/{sample}")

    df = extract_mechanical_properties(
        str(raw_dir) + "/",
        contact_depth_min=params.contact_depth_min,
        contact_depth_max=params.contact_depth_max,
        load_drop_threshold=params.load_drop_threshold,
    )

    out_dir = root / "output" / "IndentData" / sample
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "NanoMech.csv"
    df.to_csv(csv_path, index=False)
    mech_dir = root / "data" / "NanoInd" / f"{sample}_mech"
    mech_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, mech_dir / "NanoMech.csv")

    nan = {c: float(df[c].isna().mean()) for c in ("H", "M", "L")}
    nan_status = qc.nan_ratio_status(nan)
    qc_metrics = {
        "script": "IndentData_processing.py",
        "rows": int(len(df)),
        "nan_ratio": nan,
        "nan_status": nan_status,
    }
    status = ToolStatus.FAIL if len(df) == 0 else ToolStatus(nan_status)
    return ToolResult(
        tool_name=TOOL_NAME, version=VERSION, status=status,
        qc_metrics=qc_metrics,
        artifacts=[rel_artifact(csv_path), rel_artifact(mech_dir / "NanoMech.csv")],
        duration_s=time.monotonic() - t0,
    )


def run(params: IndentProcessingParams) -> ToolResult:
    return execute(TOOL_NAME, params, _work)


def main() -> int:
    """CLI 入口：python -m rhea_agent.tools.indent_processing --help"""
    return cli_main(
        TOOL_NAME, VERSION, IndentProcessingParams, run,
        description="从 NanoInd 原始 .txt 提取力学性能（H/M/L），输出 NanoMech.csv（流水线 Step 1）。",
        epilog="""调用示例:
  # 影子模式（默认，不触碰正式目录）处理 active_sample（UFH1）
  python -m rhea_agent.tools.indent_processing --run-id val01

  # 自定义 Contact Depth 窗口
  python -m rhea_agent.tools.indent_processing --run-id val01 --contact-depth-min 0.04 --contact-depth-max 0.09
""",
        extra_args=[
            (("--sample",), dict(default=None, help="样品名（默认读 config.json active_sample）"), "sample"),
            (("--contact-depth-min",), dict(type=float, default=None, help="Contact Depth 下限 µm（默认 0.04）"), "contact_depth_min"),
            (("--contact-depth-max",), dict(type=float, default=None, help="Contact Depth 上限 µm（默认 0.09）"), "contact_depth_max"),
            (("--load-drop-threshold",), dict(type=int, default=None, help="load drop 连续下降点数（默认 1）"), "load_drop_threshold"),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())

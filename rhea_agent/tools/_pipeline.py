"""子进程流水线工具公共实现：模块级脚本以 CWD=<runroot>/codes_for_rhea 运行。"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.runtime.runner import ScriptExecutionError, ScriptTimeoutError
from rhea_agent.tools.base import (
    BaseToolParams, CODES_DIR, rel_artifact, resolve_runroot, run_pipeline_script,
)

if str(CODES_DIR) not in sys.path:
    sys.path.insert(0, str(CODES_DIR))


def run_pipeline_tool(tool_name: str, version: str, script: str,
                      params: BaseToolParams,
                      qc_fn: Callable[[Path, str], tuple[dict, ToolStatus]],
                      artifacts_fn: Callable[[Path, str], list[str]],
                      script_args: list[str] | None = None) -> ToolResult:
    """运行模块级流水线脚本并组装 ToolResult。

    超时来源：params.timeout_s 显式传入优先，否则取注册表 ToolSpec.timeout_s。
    """
    from config_loader import get_active_sample_name
    from rhea_agent.runtime.guards import get_tool_spec

    t0 = time.monotonic()
    sample = getattr(params, "sample", None) or get_active_sample_name()
    root = resolve_runroot(params, sample)
    timeout = params.timeout_s or get_tool_spec(tool_name).timeout_s
    try:
        outcome = run_pipeline_script(script, root, args=script_args,
                                      timeout_s=timeout)
    except ScriptTimeoutError:
        raise
    except ScriptExecutionError:
        raise

    qc_metrics, qc_status = qc_fn(root, sample)
    qc_metrics["script"] = script
    qc_metrics["script_duration_s"] = round(outcome.duration_s, 2)
    qc_metrics["stdout_tail"] = outcome.stdout_tail[-1000:]
    status = qc_status
    artifacts = artifacts_fn(root, sample)
    missing = [a for a in artifacts
               if not (Path(a) if Path(a).is_absolute()
                       else _abs(a)).exists()]
    if missing:
        status = ToolStatus.FAIL
        qc_metrics["missing_artifacts"] = missing
    return ToolResult(
        tool_name=tool_name, version=version, status=status,
        qc_metrics=qc_metrics, artifacts=artifacts,
        duration_s=time.monotonic() - t0,
    )


def _abs(rel: str) -> Path:
    from rhea_agent.runtime.audit import PROJECT_ROOT
    return PROJECT_ROOT / rel

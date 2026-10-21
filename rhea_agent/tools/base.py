"""工具层公共基座：参数基类、运行根解析、CLI 入口工厂。

每个工具模块提供：
- ``XxxParams``：Pydantic 入参 Schema；
- ``run(params) -> ToolResult``：经 guards.guarded 包装的执行函数；
- ``main()``：argparse CLI（``python -m rhea_agent.tools.<name> --help``）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from rhea_agent.runtime.audit import PROJECT_ROOT
from rhea_agent.runtime.guards import check_write_path
from rhea_agent.runtime.result import ToolResult
from rhea_agent.runtime.runner import run_script, ScriptOutcome
from rhea_agent.runtime.runroot import build_shadow_runroot, production_runroot

CODES_DIR = PROJECT_ROOT / "codes_for_rhea"


class BaseToolParams(BaseModel):
    """工具公共参数。"""

    run_id: str = Field(default="default", description="运行 ID，审计日志写入 runs/<run_id>/")
    mode: str = Field(
        default="shadow", pattern="^(shadow|production)$",
        description="运行模式：shadow=在 tmp/run_<run_id>/root 影子目录运行（默认，安全）；"
                    "production=直接读写正式 data/ 与 output/（高影响，需 allow_production）")
    allow_production: bool = Field(
        default=False, description="人工确认标志：mode=production 时必须显式置 true")
    timeout_s: Optional[int] = Field(default=None, description="超时秒数，缺省用工具注册默认值")


def resolve_runroot(params: BaseToolParams, sample: str) -> Path:
    """按 mode 解析运行根。production 需 allow_production=True（人工确认门）。"""
    if params.mode == "production":
        if not params.allow_production:
            raise PermissionError(
                "mode=production 会写入正式 data//output/ 目录，"
                "须人工确认后设置 allow_production=true")
        return production_runroot()
    return build_shadow_runroot(params.run_id, sample)


def run_pipeline_script(script_name: str, root: Path,
                        args: list[str] | None = None,
                        timeout_s: int = 600) -> ScriptOutcome:
    """在 <root>/codes_for_rhea 下以 CWD 运行脚本（相对路径随之重定向）。"""
    return run_script(script_name, cwd=root / "codes_for_rhea",
                      args=args, timeout_s=timeout_s)


def rel_artifact(path: Path) -> str:
    """产出路径转项目相对形式。"""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def execute(tool_name: str, params: BaseToolParams,
            work_fn: Callable[[BaseToolParams], ToolResult]) -> ToolResult:
    """工具执行标准包装：白名单检查 → 计时 → 异常包装为 Fail → 审计日志。"""
    import time

    from rhea_agent.runtime.audit import AuditLogger
    from rhea_agent.runtime.guards import get_tool_spec

    spec = get_tool_spec(tool_name)  # 未注册抛 GuardError
    t0 = time.monotonic()
    try:
        result = work_fn(params)
    except Exception as exc:  # 统一失败表示，不抛出
        result = ToolResult.fail(tool_name, spec.version, exc,
                                 duration_s=time.monotonic() - t0)
    AuditLogger(params.run_id).log_call(
        tool_name, spec.version, params.model_dump(), result)
    return result


def cli_main(tool_name: str, version: str, params_model: type[BaseModel],
             run_func: Callable[[BaseModel], ToolResult],
             description: str, epilog: str,
             extra_args: Optional[list[tuple]] = None) -> int:
    """通用 CLI 入口。

    Parameters:
        extra_args: 额外 argparse 参数定义，元素为
            (flags(tuple), kwargs(dict), 目标字段名(str))，值并入 Params。
    """
    parser = argparse.ArgumentParser(
        prog=f"python -m rhea_agent.tools.{tool_name}",
        description=f"{description}\n\n工具版本: {version}",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run-id", default="default",
                        help="运行 ID（审计日志 runs/<run_id>/tool_calls.jsonl），默认 default")
    parser.add_argument("--mode", choices=["shadow", "production"], default="shadow",
                        help="运行模式：shadow=影子目录运行（默认）；production=写正式目录（需 --allow-production）")
    parser.add_argument("--allow-production", action="store_true",
                        help="人工确认标志：允许 production 模式写正式 data//output/")
    parser.add_argument("--timeout-s", type=int, default=None,
                        help="超时秒数（默认取工具注册值）")
    fields: dict[str, str] = {}
    for flags, kwargs, dest in extra_args or []:
        kwargs.pop("dest", None)
        parser.add_argument(*flags, dest=dest, **kwargs)
        fields[dest] = dest

    # Windows GBK 控制台无法打印 µm 等字符时降级替换
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ns = parser.parse_args()
    payload = {"run_id": ns.run_id, "mode": ns.mode,
               "allow_production": ns.allow_production, "timeout_s": ns.timeout_s}
    for dest in fields:
        payload[dest] = getattr(ns, dest)
    try:
        params = params_model(**{k: v for k, v in payload.items() if v is not None
                                 or k in ("allow_production",)})
    except Exception as exc:
        print(f"参数校验失败: {exc}", file=sys.stderr)
        return 2

    result = run_func(params)
    print(result.model_dump_json(indent=2))
    return 0 if result.status.value != "Fail" else 1

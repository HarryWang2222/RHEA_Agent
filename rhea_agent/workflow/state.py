"""工作流状态定义（LangGraph 显式状态，TypedDict 结构化保存，不依赖对话历史）。"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

import operator


def _merge_dict(a: dict, b: dict) -> dict:
    out = dict(a)
    out.update(b)
    return out


class WorkflowState(TypedDict, total=False):
    """UFH1 建库工作流状态。

    results: tool_name -> ToolResult dict（最近一次成功/最终结果）。
    decisions: 决策溯源记录 [{step, decided_by, detail}]，
        decided_by ∈ rule / tool / human / llm。
    attempts: tool_name -> 已尝试次数（含重试）。
    """

    run_id: str
    thread_id: str
    sample: str
    mode: str                     # shadow / production
    allow_production: bool
    branches: list[str]           # 可选支线: ebsd
    pause_before: str | None      # 调试：在指定节点前 interrupt（演示中断恢复）

    results: Annotated[dict[str, Any], _merge_dict]
    decisions: Annotated[list[dict[str, str]], operator.add]
    attempts: Annotated[dict[str, int], _merge_dict]

    failed: bool
    failure_reason: str | None
    report_path: str | None

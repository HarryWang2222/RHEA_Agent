"""LangChain 工具适配层。

把 rhea_agent/tools/ 的 9 个受控工具包装为 LangChain StructuredTool：
- 入参 JSON Schema 来自各工具的 Pydantic Params 模型（剔除 run_id/mode/
  allow_production/timeout_s；核心工艺参数 contact_depth_*、load_drop_threshold、
  cell_size_multiplier 亦不暴露 —— 均由控制层注入默认值）；
- 执行仍走 runtime 白名单（TOOL_REGISTRY）+ 路径守卫 + 审计，模型无法绕过注册表。

只回传紧凑结构化摘要（status / qc_metrics / error / duration），不回传原始数据。
"""

from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, create_model

from rhea_agent.runtime.audit import sanitize

# 控制层保留字段：不向模型暴露。
# - run_id/mode/allow_production/timeout_s：执行控制；
# - 核心工艺参数（contact_depth_*、load_drop_threshold、cell_size_multiplier）：
#   按 AgentInstruction.md §6.4，改变核心处理参数属人工确认事项，
#   LLM 不可见，由控制层注入原脚本 __main__ 默认值；
# - QC 阈值定义于 tools/qc.py 模块常量，本身即不在任何工具入参中。
_RESERVED = ("run_id", "mode", "allow_production", "timeout_s",
             "contact_depth_min", "contact_depth_max", "load_drop_threshold",
             "cell_size_multiplier")


def _exposed_schema(params_model: type[BaseModel]) -> type[BaseModel]:
    """从 Params 模型派生暴露给 LLM 的入参 Schema（剔除控制层保留字段）。"""
    fields = {
        name: (f.annotation, f.default if not f.is_required() else ...)
        for name, f in params_model.model_fields.items()
        if name not in _RESERVED
    }
    return create_model(f"{params_model.__name__}Exposed",
                        __config__={"extra": "forbid"}, **fields)


def _collect_tools() -> list[tuple[str, type[BaseModel], Callable, str]]:
    """导入全部工具模块，收集 (名称, Params 模型, run 函数, 描述)。"""
    from rhea_agent.tools import (
        calc_descriptors, data_preprocessing, db_inspect, ebsd_alignment,
        ebsd_features, ebsd_import, indent_processing,
        nanoind_eds_merge, schema_check,
    )
    mods = [indent_processing, nanoind_eds_merge, data_preprocessing,
            calc_descriptors,
            ebsd_import, ebsd_alignment, ebsd_features,
            db_inspect, schema_check]
    out = []
    for m in mods:
        params_model = next(v for v in vars(m).values()
                            if isinstance(v, type) and issubclass(v, BaseModel)
                            and v is not BaseModel
                            and v.__module__ == m.__name__)
        doc = (m.__doc__ or "").strip().splitlines()[0]
        out.append((m.TOOL_NAME, params_model, m.run, doc))
    return out


def _compact_result(result) -> str:
    """ToolResult → 回传给模型的紧凑 JSON（QC 指标与摘要，无原始数据）。

    stdout_tail 等长文本截短至 200 字符（完整内容保留在审计 jsonl 中）。
    """
    qc = dict(sanitize(result.qc_metrics))
    if isinstance(qc.get("stdout_tail"), str):
        qc["stdout_tail"] = qc["stdout_tail"][-200:]
    payload = {
        "tool_name": result.tool_name,
        "version": result.version,
        "status": result.status.value,
        "qc_metrics": qc,
        "error": result.error.model_dump() if result.error else None,
        "duration_s": round(result.duration_s, 2),
    }
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return text[:6000]  # 上限保护，避免超长回传


def build_langchain_tools(run_id: str) -> list[StructuredTool]:
    """构建绑定指定 run_id 的 LangChain 工具列表（shadow 模式强制）。"""
    tools = []
    for name, params_model, run_func, doc in _collect_tools():
        exposed = _exposed_schema(params_model)

        def _make(rf=run_func, pm=params_model, n=name):
            def _invoke(**kwargs) -> str:
                params = pm(run_id=run_id, mode="shadow", **kwargs)
                return _compact_result(rf(params))
            _invoke.__name__ = n
            return _invoke

        tools.append(StructuredTool.from_function(
            func=_make(),
            name=name,
            description=doc + "（参数定义见 JSON Schema；执行受白名单/守卫/审计约束，"
                              "默认在影子副本上运行，不影响正式数据）",
            args_schema=exposed,
        ))
    return tools

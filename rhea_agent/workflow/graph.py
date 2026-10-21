"""LangGraph 显式工作流组装：UFH1 建库主链 + 可选 EBSD 支线。

主链：input_check → indent_processing → nanoind_eds_merge → data_preprocessing
→ calc_descriptors → [ebsd_import → ebsd_alignment → ebsd_features]
→ schema_check → report。
每个工具节点后接确定性质量门（Fail → terminate）；失败路径如实记录。
检查点：SqliteSaver 存 runs/<run_id>/checkpoints.db，支持中断恢复。
"""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from rhea_agent.runtime.audit import PROJECT_ROOT
from rhea_agent.workflow.nodes import (
    input_check, make_tool_node, report_node, schema_check_node, terminate_node,
)
from rhea_agent.workflow.state import WorkflowState

MAIN_CHAIN = ["indent_processing", "nanoind_eds_merge", "data_preprocessing",
              "calc_descriptors"]
EBSD_CHAIN = ["ebsd_import", "ebsd_alignment", "ebsd_features"]


def build_graph(branches: list[str] | None = None):
    """组装并编译工作流图（不绑定 checkpointer，由调用方提供）。"""
    branches = branches or []
    chain = list(MAIN_CHAIN)
    if "ebsd" in branches:
        chain += EBSD_CHAIN

    g = StateGraph(WorkflowState)
    g.add_node("input_check", input_check)
    for name in chain:
        g.add_node(name, make_tool_node(name))
    g.add_node("schema_check", schema_check_node)
    g.add_node("report", report_node)
    g.add_node("terminate", terminate_node)

    g.set_entry_point("input_check")
    g.add_conditional_edges(
        "input_check", lambda s: "terminate" if s.get("failed") else chain[0],
        {"terminate": "terminate", chain[0]: chain[0]})
    for i, name in enumerate(chain):
        nxt = chain[i + 1] if i + 1 < len(chain) else "schema_check"
        g.add_conditional_edges(
            name, lambda s, n=nxt: "terminate" if s.get("failed") else n,
            {"terminate": "terminate", nxt: nxt})
    g.add_conditional_edges(
        "schema_check", lambda s: "terminate" if s.get("failed") else "report",
        {"terminate": "terminate", "report": "report"})
    g.add_edge("report", END)
    g.add_edge("terminate", END)
    return g


def get_checkpointer(run_id: str):
    """SqliteSaver 检查点，存 runs/<run_id>/checkpoints.db。"""
    run_dir = PROJECT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return SqliteSaver.from_conn_string(str(run_dir / "checkpoints.db"))


def compile_workflow(run_id: str, branches: list[str] | None = None):
    """编译带检查点的工作流。thread_id 即 run_id。"""
    cm = get_checkpointer(run_id)
    checkpointer = cm.__enter__() if hasattr(cm, "__enter__") else cm
    graph = build_graph(branches).compile(checkpointer=checkpointer)
    return graph, cm

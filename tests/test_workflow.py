"""工作流级测试：Fail 路由、受限重试上限、中断恢复、非法支线。

为避免重跑长链，工具节点的 run 函数用猴子补丁替换为快速假结果；
input_check 使用真实逻辑（只读检查）。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langgraph.types import Command

from rhea_agent.runtime.result import ToolResult, ToolStatus
from rhea_agent.workflow.graph import compile_workflow
from rhea_agent.workflow.nodes import make_tool_node


def _fake_result(name: str, status: ToolStatus) -> ToolResult:
    return ToolResult(tool_name=name, version="1.0.0", status=status,
                      qc_metrics={"fake": True}, duration_s=0.01)


@pytest.fixture()
def fast_tools(monkeypatch):
    """把所有流水线工具与 schema_check 的 run 替换为快速假 Pass。"""
    import importlib
    for name in ("indent_processing", "nanoind_eds_merge", "data_preprocessing",
                 "calc_descriptors", "schema_check"):
        mod = importlib.import_module(f"rhea_agent.tools.{name}")
        monkeypatch.setattr(mod, "run",
                            lambda params, n=name: _fake_result(n, ToolStatus.PASS))


def _base_state(run_id: str, pause_before=None) -> dict:
    return {"run_id": run_id, "thread_id": run_id, "sample": "UFH1",
            "mode": "shadow", "allow_production": False, "branches": [],
            "pause_before": pause_before, "results": {}, "decisions": [],
            "attempts": {}, "failed": False, "failure_reason": None}


def test_missing_sample_fail_route():
    """缺失样品：input_check Fail → terminate 安全终止，不进入工具链。"""
    import shutil
    from rhea_agent.runtime.audit import PROJECT_ROOT
    shutil.rmtree(PROJECT_ROOT / "runs" / "pytest_wf_fail", ignore_errors=True)
    graph, cm = compile_workflow("pytest_wf_fail")
    try:
        state = graph.invoke(
            {**_base_state("pytest_wf_fail"), "sample": "NOPE"},
            config={"configurable": {"thread_id": "pytest_wf_fail"}})
    finally:
        cm.__exit__(None, None, None)
    assert state["failed"] is True
    assert "NOPE" in state["failure_reason"]
    assert "nanoind_eds_merge" not in state["results"]


def test_retry_limit_on_injected_fail(monkeypatch):
    """注入 Fail：重试次数 = max_retries+1，超限后 failed=True。"""
    import rhea_agent.tools.indent_processing as mod
    calls = {"n": 0}

    def fake_run(params):
        calls["n"] += 1
        return _fake_result("indent_processing", ToolStatus.FAIL)

    monkeypatch.setattr(mod, "run", fake_run)
    node = make_tool_node("indent_processing")
    out = node(_base_state("pytest_wf_retry"))
    assert calls["n"] == 2          # max_retries=1 → 共 2 次尝试
    assert out["failed"] is True
    assert out["attempts"]["indent_processing"] == 2


def test_interrupt_and_resume(fast_tools):
    """pause-before 中断后可从检查点恢复至完成，决策溯源含 human 记录。"""
    import shutil
    from rhea_agent.runtime.audit import PROJECT_ROOT
    rid = "pytest_wf_pause"
    shutil.rmtree(PROJECT_ROOT / "runs" / rid, ignore_errors=True)  # 清理残留检查点
    shutil.rmtree(PROJECT_ROOT / "tmp" / f"run_{rid}", ignore_errors=True)
    graph, cm = compile_workflow(rid)
    try:
        cfg = {"configurable": {"thread_id": rid}}
        state = graph.invoke(_base_state(rid, pause_before="data_preprocessing"),
                             config=cfg)
        assert state.get("__interrupt__"), "应在 data_preprocessing 前中断"
        assert "data_preprocessing" not in state.get("results", {})

        state = graph.invoke(Command(resume=True), config=cfg)
        assert not state.get("__interrupt__")
        assert state["failed"] is False
        assert state["report_path"] is not None
        human = [d for d in state["decisions"] if d["decided_by"] == "human"]
        assert human and "断点恢复" in human[0]["detail"]
    finally:
        cm.__exit__(None, None, None)


def test_invalid_branch_rejected():
    """非法支线名在参数校验阶段被拒绝。"""
    from rhea_agent.workflow.run import execute
    args = SimpleNamespace(resume=None, run_id="pytest_wf_bad", branches="bogus",
                           sample="UFH1", mode="shadow", allow_production=False,
                           pause_before=None, resume_value="true")
    with pytest.raises(ValueError):
        execute(args)


def test_schema_check_fail_route(fast_tools, monkeypatch):
    """建库验证 Fail → 路由到 terminate（生成简版报告），report 不执行两次。"""
    import importlib
    import shutil
    from rhea_agent.runtime.audit import PROJECT_ROOT
    mod = importlib.import_module("rhea_agent.tools.schema_check")
    monkeypatch.setattr(mod, "run",
                        lambda params: _fake_result("schema_check", ToolStatus.FAIL))
    rid = "pytest_wf_schemfail"
    shutil.rmtree(PROJECT_ROOT / "runs" / rid, ignore_errors=True)
    graph, cm = compile_workflow(rid)
    try:
        state = graph.invoke(_base_state(rid),
                             config={"configurable": {"thread_id": rid}})
    finally:
        cm.__exit__(None, None, None)
    assert state["failed"] is True
    assert "schema_check" in state["failure_reason"]
    # terminate 生成简版报告
    assert state.get("report_path", "").endswith("workflow_report.md")
    assert (PROJECT_ROOT / state["report_path"]).is_file()

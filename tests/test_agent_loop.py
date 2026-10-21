"""Agent 闭环测试（mock LLM，不消耗 DeepSeek 额度）。"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

import rhea_agent.agent_loop as loop

REAL_DB = "data/database/ufh1.db"


class FakeChatModel:
    """按脚本返回 AIMessage 的假模型（record 每次 invoke 入参）。"""

    def __init__(self, script):
        self._script = list(script)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        assert self._script, "脚本耗尽：闭环未按预期结束"
        return self._script.pop(0)


def _ai(content="", tool_calls=None):
    return AIMessage(content=content, tool_calls=tool_calls or [])


def _tc(name, args, i=1):
    return {"name": name, "args": args, "id": f"call_{i}"}


@pytest.fixture()
def mock_model(monkeypatch):
    holder = {}

    def factory(script):
        model = FakeChatModel(script)
        holder["model"] = model
        monkeypatch.setattr(loop, "get_chat_model", lambda: model)
        return model
    return factory


def test_loop_tool_call_and_finish(mock_model):
    """LLM 选择只读工具 → 本地执行 → 结果回传 → 结束。"""
    mock_model([
        _ai(tool_calls=[_tc("db_inspect", {"db_path": REAL_DB})]),
        _ai(content="数据库共 9 张表，一切正常。"),
    ])
    stats = loop.run_agent_loop("检查数据库", run_id="pytest_loop1", max_steps=5)
    assert stats["finish_reason"] == "completed"
    assert stats["tool_calls"] == 1 and stats["llm_requests"] == 2
    assert stats["invalid_param_calls"] == 0
    assert "9 张表" in stats["final_answer"]


def test_loop_unknown_tool_counted(mock_model):
    """模型调用白名单外工具：拒绝并计入 invalid_param_calls，如实回传。"""
    mock_model([
        _ai(tool_calls=[_tc("evil_shell", {"cmd": "rm -rf"})]),
        _ai(content="明白，只能使用注册工具。"),
    ])
    stats = loop.run_agent_loop("任务", run_id="pytest_loop2", max_steps=5)
    assert stats["invalid_param_calls"] == 1
    assert stats["finish_reason"] == "completed"


def test_loop_fail_reported_honestly(mock_model):
    """工具 Fail（守卫拒绝写正式库）如实回传，per_tool_failures 计数。"""
    mock_model([
        _ai(tool_calls=[_tc("ebsd_features", {"db_path": REAL_DB})]),
        _ai(content="执行被守卫拒绝，如实报告失败。"),
    ])
    stats = loop.run_agent_loop("任务", run_id="pytest_loop3", max_steps=5)
    assert stats["finish_reason"] == "completed"
    assert stats["per_tool_failures"]["ebsd_features"] == 1
    assert "拒绝" in stats["final_answer"]


def test_loop_retry_limit_blocks_repeat(mock_model):
    """同一工具连续失败达上限后，再次调用被拦截。"""
    mock_model([
        _ai(tool_calls=[_tc("ebsd_features", {"db_path": REAL_DB})]),
        _ai(tool_calls=[_tc("ebsd_features", {"db_path": REAL_DB})]),
        _ai(tool_calls=[_tc("ebsd_features", {"db_path": REAL_DB})]),
        _ai(content="达到重试上限，终止。"),
    ])
    stats = loop.run_agent_loop("任务", run_id="pytest_loop4", max_steps=6)
    # max_retries=1 → 第 3 次调用被拦截（不计入失败）
    assert stats["per_tool_failures"]["ebsd_features"] == 2


def test_loop_max_steps(mock_model):
    """模型持续调用工具时受 max_steps 限制。"""
    mock_model([_ai(tool_calls=[_tc("db_inspect", {"db_path": REAL_DB, },
                                                  )])] * 5)
    stats = loop.run_agent_loop("任务", run_id="pytest_loop5", max_steps=2)
    assert stats["finish_reason"] == "max_steps_reached"
    assert stats["steps"] == 2


def test_loop_invalid_args_validation(mock_model):
    """非法参数（多余字段）被 Pydantic 拒绝并如实回传纠正。"""
    mock_model([
        _ai(tool_calls=[_tc("db_inspect", {"db_path": REAL_DB, "bogus": 1})]),
        _ai(tool_calls=[_tc("db_inspect", {"db_path": REAL_DB})]),
        _ai(content="修正参数后成功。"),
    ])
    stats = loop.run_agent_loop("任务", run_id="pytest_loop6", max_steps=6)
    assert stats["invalid_param_calls"] == 1
    assert stats["finish_reason"] == "completed"

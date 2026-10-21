"""工具级测试：正常/缺失输入、参数校验、守卫作用域、Schema、幂等、审计。

只使用只读工具与快速路径；长耗时工具（merge 等子进程工具）不进单元测试。
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from rhea_agent.runtime.guards import GuardError, check_write_path
from rhea_agent.runtime.result import ToolResult, ToolStatus

REAL_DB = "data/database/ufh1.db"


# ---------- db_inspect（只读，对正式库） ----------

def test_db_inspect_real_db_pass():
    from rhea_agent.tools.db_inspect import DbInspectParams, run
    r = run(DbInspectParams(run_id="pytest_tools", db_path=REAL_DB))
    assert r.status == ToolStatus.PASS
    assert r.qc_metrics["table_count"] == 9
    names = {t["table"] for t in r.qc_metrics["tables"]}
    assert {"merged_data", "Features", "PhysicalDescriptors"} <= names


def test_db_inspect_missing_db_fail():
    from rhea_agent.tools.db_inspect import DbInspectParams, run
    r = run(DbInspectParams(run_id="pytest_tools", db_path="tmp/no_such.db"))
    assert r.status == ToolStatus.FAIL
    assert r.error is not None and r.error.type == "FileNotFoundError"


def test_schema_check_real_db_consistent():
    from rhea_agent.tools.schema_check import SchemaCheckParams, run
    r = run(SchemaCheckParams(run_id="pytest_tools", db_path=REAL_DB))
    assert r.status in (ToolStatus.PASS, ToolStatus.WARNING)  # 既有索引缺失告警属 Warning
    assert r.qc_metrics["consistent"] is True
    counts = r.qc_metrics["table_counts"]
    assert counts["merged_data"] == counts["Features"] == counts["PhysicalDescriptors"]


# ---------- 参数校验 ----------

def test_params_reject_wrong_type():
    from rhea_agent.tools.db_inspect import DbInspectParams
    with pytest.raises(ValidationError):
        DbInspectParams(db_path=123)


def test_adapter_rejects_extra_field():
    """adapter 暴露给 LLM 的 Schema 为 extra=forbid，非法参数被如实拒绝。"""
    from rhea_agent.tools.adapter import build_langchain_tools
    tools = {t.name: t for t in build_langchain_tools("pytest_tools")}
    with pytest.raises(ValidationError):
        tools["db_inspect"].invoke({"db_path": REAL_DB, "bogus": 1})


def test_adapter_hides_control_fields():
    """run_id/mode/allow_production/timeout_s 不向模型暴露。"""
    from rhea_agent.tools.adapter import build_langchain_tools
    for t in build_langchain_tools("pytest_tools"):
        assert not {"run_id", "mode", "allow_production",
                    "timeout_s"} & set(t.args_schema.model_fields)


def test_adapter_guard_denial_returns_fail():
    """EBSD 工具写正式库且无人工确认 → Fail/PermissionError（不抛出、不掩盖）。"""
    from rhea_agent.tools.adapter import build_langchain_tools
    tools = {t.name: t for t in build_langchain_tools("pytest_tools")}
    out = json.loads(tools["ebsd_features"].invoke({"db_path": REAL_DB}))
    assert out["status"] == "Fail"
    assert out["error"]["type"] == "PermissionError"


# ---------- 守卫作用域 ----------

@pytest.mark.parametrize("path", [
    "data/NanoInd/UFH1/x.txt", "data/EDS/UFH1/HF.csv", "data/EBSD/UFH1.h5",
])
def test_guard_denies_raw_data_writes(path):
    with pytest.raises(GuardError):
        check_write_path(path)


@pytest.mark.parametrize("path", [
    "output/x.txt", "tmp/x.txt", "runs/x.jsonl", "sandbox/x.py",
    "data/database/ufh1.db",
])
def test_guard_allows_scoped_writes(path):
    assert check_write_path(path).is_absolute()


def test_guard_denies_outside_project():
    with pytest.raises(GuardError):
        check_write_path("D:/elsewhere/x.txt")


# ---------- 结果 Schema 与幂等 ----------

def test_tool_result_schema_roundtrip():
    r = ToolResult(tool_name="t", version="1.0.0", status=ToolStatus.PASS,
                   qc_metrics={"n": 1}, artifacts=[], duration_s=0.1)
    parsed = ToolResult.model_validate(json.loads(r.model_dump_json()))
    assert parsed.status == ToolStatus.PASS


def test_db_inspect_idempotent():
    """重复运行只读工具结果一致（幂等），且不产生写副作用。"""
    from rhea_agent.tools.db_inspect import DbInspectParams, run
    r1 = run(DbInspectParams(run_id="pytest_tools", db_path=REAL_DB))
    r2 = run(DbInspectParams(run_id="pytest_tools", db_path=REAL_DB))
    assert r1.qc_metrics["tables"] == r2.qc_metrics["tables"]
    assert r1.status == r2.status == ToolStatus.PASS


def test_audit_log_written():
    """每次调用写入 runs/<run_id>/tool_calls.jsonl，无密钥泄露。"""
    from rhea_agent.runtime.audit import PROJECT_ROOT
    from rhea_agent.tools.db_inspect import DbInspectParams, run
    run(DbInspectParams(run_id="pytest_audit", db_path=REAL_DB))
    log = PROJECT_ROOT / "runs" / "pytest_audit" / "tool_calls.jsonl"
    assert log.is_file()
    rec = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["tool_name"] == "db_inspect" and rec["status"] == "Pass"
    assert "sk-" not in log.read_text(encoding="utf-8")


def test_adapter_hides_process_params():
    """核心工艺参数（§6.4 人工确认事项）不向 LLM 暴露。"""
    from rhea_agent.tools.adapter import build_langchain_tools
    tools = {t.name: t for t in build_langchain_tools("pytest_tools")}
    assert "contact_depth_min" not in tools["indent_processing"].args_schema.model_fields
    assert "load_drop_threshold" not in tools["indent_processing"].args_schema.model_fields
    assert "cell_size_multiplier" not in tools["ebsd_import"].args_schema.model_fields


def test_compare_parquet_baseline_self_pass(tmp_path):
    """基线自比 Pass；扰动副本 Fail。"""
    import pandas as pd
    from rhea_agent.tools import qc
    baseline = "data/database/UFH1_features.parquet"
    rep = qc.compare_parquet(baseline, baseline)
    assert rep["status"] == "Pass" and rep["row_count_match"]

    df = pd.read_parquet(baseline)
    df.loc[0, "HF"] = df.loc[0, "HF"] + 1.0  # 扰动一行
    perturbed = tmp_path / "perturbed.parquet"
    df.to_parquet(perturbed, index=False)
    rep2 = qc.compare_parquet(baseline, perturbed)
    assert rep2["status"] == "Fail"
    assert rep2["per_column"]["HF"]["allclose"] is False

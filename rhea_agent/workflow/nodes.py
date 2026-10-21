"""工作流节点：输入检查、工具节点工厂（含质量门与受限重试）、报告、终止。

质量门规则（确定性，LLM 不参与裁决）：
- 工具返回 ToolResult.status（由 tools.qc 判定）：Pass/Warning → 继续；Fail → 重试
  （上限 = 注册表 max_retries，不含首次）→ 仍 Fail 则 failed=True，路由至 terminate。
- production 模式下的高风险节点（写正式库）先经 interrupt 人工确认。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from langgraph.types import interrupt

from rhea_agent.runtime.audit import PROJECT_ROOT
from rhea_agent.runtime.guards import TOOL_REGISTRY
from rhea_agent.tools.base import CODES_DIR

if str(CODES_DIR) not in sys.path:
    sys.path.insert(0, str(CODES_DIR))

# 写正式库的高影响节点（production 模式需人工确认）
HIGH_RISK_NODES = {"nanoind_eds_merge", "data_preprocessing", "calc_descriptors",
                   "ebsd_import", "ebsd_alignment", "ebsd_features"}


def _shadow_db_path(run_id: str, sample: str) -> Path:
    return PROJECT_ROOT / "tmp" / f"run_{run_id}" / "root" / "data" / "database" / f"{sample}.db"


def input_check(state) -> dict:
    """输入检查节点（规则决定）：确认样品数据目录与关键输入齐备。"""
    from config_loader import get_eds_source_config

    sample = state["sample"]
    data = PROJECT_ROOT / "data"
    missing: list[str] = []
    try:
        eds_cfg = get_eds_source_config(sample)
    except Exception as exc:
        return {
            "failed": True,
            "failure_reason": f"样品配置错误: {exc}",
            "decisions": [{"step": "input_check", "decided_by": "rule",
                           "detail": f"样品配置错误: {exc}"}],
            "results": {"input_check": {"status": "Fail",
                                        "qc_metrics": {"error": str(exc)[:300]}}},
        }
    for rel in (f"NanoInd/{sample}", f"NanoInd/{sample}_axis/AxisX",
                f"NanoInd/{sample}_axis/AxisY"):
        if not (data / rel).is_dir():
            missing.append(f"data/{rel}")
    if eds_cfg["source"] == "spd":
        if not (data / eds_cfg["spd_file"]).is_file():
            missing.append(f"data/{eds_cfg['spd_file']}")
    elif not (data / "EDS" / sample).is_dir():
        missing.append(f"data/EDS/{sample}")
    if not (data / "database" / f"{sample}.db").is_file():
        missing.append(f"data/database/{sample}.db")
    if "ebsd" in state.get("branches", []):
        if not (data / "EBSD" / f"{sample}.h5").is_file():
            missing.append(f"data/EBSD/{sample}.h5")

    failed = bool(missing)
    return {
        "failed": failed,
        "failure_reason": f"输入缺失: {missing}" if failed else None,
        "decisions": [{"step": "input_check", "decided_by": "rule",
                       "detail": "输入齐备" if not failed else f"缺失 {missing}"}],
        "results": {"input_check": {"status": "Fail" if failed else "Pass",
                                    "qc_metrics": {"missing": missing}}},
    }


def make_tool_node(node_name: str):
    """构造工具节点：执行 → QC 门（受限重试）→ 写状态。

    node_name 对应 rhea_agent.tools.<node_name> 模块（须有 Params 模型与 run）。
    """
    import importlib
    mod = importlib.import_module(f"rhea_agent.tools.{node_name}")
    params_model = next(v for v in vars(mod).values()
                        if isinstance(v, type) and v.__module__ == mod.__name__
                        and hasattr(v, "model_fields"))
    spec = TOOL_REGISTRY[node_name]
    max_attempts = spec.max_retries + 1

    def node(state) -> dict:
        run_id, sample = state["run_id"], state["sample"]
        mode = state.get("mode", "shadow")

        # 调试/演示：在指定节点前中断（可用 --resume 恢复）
        if state.get("pause_before") == node_name:
            resume = interrupt(f"pause_before={node_name}：人工断点，恢复后继续")
            decisions_extra = [{"step": node_name, "decided_by": "human",
                                "detail": f"断点恢复 resume={resume!r}"}]
        else:
            decisions_extra = []

        # production 高风险节点：人工确认门
        if mode == "production" and node_name in HIGH_RISK_NODES:
            approved = interrupt(
                f"高风险节点 {node_name} 将以 production 模式写正式 data/ 目录，"
                f"是否批准？(resume=True 批准 / False 拒绝)")
            decisions_extra.append({"step": node_name, "decided_by": "human",
                                    "detail": f"production 写入审批: {approved!r}"})
            if not approved:
                return {"failed": True,
                        "failure_reason": f"人工拒绝 {node_name} 的 production 写入",
                        "decisions": decisions_extra}

        # 受限重试执行
        kwargs: dict[str, Any] = {"run_id": run_id, "mode": mode,
                                  "allow_production": state.get("allow_production", False)}
        if "sample" in params_model.model_fields:
            kwargs["sample"] = sample
        if "db_path" in params_model.model_fields:
            kwargs["db_path"] = str(_shadow_db_path(run_id, sample)) if mode == "shadow" \
                else str(PROJECT_ROOT / "data" / "database" / f"{sample}.db")
        params = params_model(**kwargs)

        result = None
        attempts = 0
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            result = mod.run(params)
            if result.status.value != "Fail":
                break
        status = result.status.value
        failed = status == "Fail"

        decisions = decisions_extra + [{
            "step": node_name, "decided_by": "rule",
            "detail": (f"QC={status}（工具 {node_name} v{result.version}，"
                       f"尝试 {attempts}/{max_attempts} 次，耗时 {result.duration_s:.1f}s）"
                       + ("；质量门 Fail→终止" if failed else "；质量门通过")),
        }]
        update = {"results": {node_name: result.model_dump(mode="json")},
                  "attempts": {node_name: attempts},
                  "decisions": decisions}
        if failed:
            update["failed"] = True
            update["failure_reason"] = (
                f"{node_name} 质量门 Fail（{attempts} 次尝试）: "
                f"{(result.error.message[:300] if result.error else 'QC Fail')}")
        return update

    node.__name__ = node_name
    return node


def schema_check_node(state) -> dict:
    """建库验证节点：对影子/正式库做只读一致性检查（单独命名以区分于流水线步骤）。"""
    import importlib
    mod = importlib.import_module("rhea_agent.tools.schema_check")
    db = _shadow_db_path(state["run_id"], state["sample"]) if state.get("mode", "shadow") == "shadow" \
        else PROJECT_ROOT / "data" / "database" / f"{state['sample']}.db"
    result = mod.run(mod.SchemaCheckParams(run_id=state["run_id"], db_path=str(db)))
    failed = result.status.value == "Fail"
    return {
        "results": {"schema_check": result.model_dump(mode="json")},
        "decisions": [{"step": "schema_check", "decided_by": "rule",
                       "detail": f"建库验证 {result.status.value}"
                                 + ("；数据库不一致→终止" if failed else "")}],
        "failed": failed,
        "failure_reason": ("schema_check 一致性 Fail" if failed else None),
    }


def report_node(state) -> dict:
    """运行报告与审计汇总节点（规则生成）。"""
    run_dir = PROJECT_ROOT / "runs" / state["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# 工作流运行报告 — run_id={state['run_id']}",
             f"- 样品: {state['sample']}  模式: {state.get('mode')}  支线: {state.get('branches')}",
             f"- 结局: {'失败: ' + str(state.get('failure_reason')) if state.get('failed') else '成功'}",
             "", "## 步骤与 QC", "",
             "| 步骤 | 状态 | 尝试 | 耗时s |", "|---|---|---|---|"]
    for name, res in state.get("results", {}).items():
        lines.append(f"| {name} | {res.get('status')} | "
                     f"{state.get('attempts', {}).get(name, 1)} | "
                     f"{round(res.get('duration_s', 0), 1)} |")
    lines += ["", "## 决策溯源", ""]
    for d in state.get("decisions", []):
        lines.append(f"- [{d['decided_by']}] {d['step']}: {d['detail']}")
    path = run_dir / "workflow_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"report_path": str(path.relative_to(PROJECT_ROOT)),
            "decisions": [{"step": "report", "decided_by": "rule",
                           "detail": f"报告已生成 {path.name}"}]}


def terminate_node(state) -> dict:
    """安全终止节点：如实记录失败，并生成简版运行报告（与成功路径同目录）。"""
    run_dir = PROJECT_ROOT / "runs" / state["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# 工作流运行报告（终止） — run_id={state['run_id']}",
             f"- 样品: {state['sample']}  模式: {state.get('mode')}",
             f"- 结局: 失败终止: {state.get('failure_reason')}",
             "", "## 已完成步骤", ""]
    for name, res in state.get("results", {}).items():
        lines.append(f"- {name}: {res.get('status')}")
    lines += ["", "## 决策溯源", ""]
    for d in state.get("decisions", []):
        lines.append(f"- [{d['decided_by']}] {d['step']}: {d['detail']}")
    path = run_dir / "workflow_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"report_path": str(path.relative_to(PROJECT_ROOT)),
            "decisions": [{"step": "terminate", "decided_by": "rule",
                           "detail": f"安全终止: {state.get('failure_reason')}"
                                     f"；简版报告 {path.name}"}]}

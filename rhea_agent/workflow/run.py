"""工作流 CLI 入口。

用法:
    python -m rhea_agent.workflow.run --sample UFH1
    python -m rhea_agent.workflow.run --sample UFH1 --branches ebsd
    python -m rhea_agent.workflow.run --sample UFH1 --pause-before calc_descriptors
    python -m rhea_agent.workflow.run --resume <run_id> --resume-value true

默认全程 shadow 影子模式（写入 tmp/run_<run_id>/root，不触碰正式数据）。
中断恢复：thread_id = run_id，检查点在 runs/<run_id>/checkpoints.db。
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from langgraph.types import Command

from rhea_agent.runtime.audit import PROJECT_ROOT, sanitize
from rhea_agent.workflow.graph import compile_workflow


def execute(args) -> dict:
    """执行或恢复工作流，返回最终状态摘要。"""
    run_id = args.resume or args.run_id or time.strftime("wf_%Y%m%d_%H%M%S")
    branches = [b.strip() for b in (args.branches or "").split(",") if b.strip()]
    for b in branches:
        if b not in ("ebsd",):
            raise ValueError(f"未知支线 {b!r}，可选: ebsd")

    graph, cm = compile_workflow(run_id, branches)
    try:
        config = {"configurable": {"thread_id": run_id}}
        if args.resume:
            payload = Command(resume=str(args.resume_value).lower() == "true")
        else:
            payload = {
                "run_id": run_id, "thread_id": run_id, "sample": args.sample,
                "mode": args.mode, "allow_production": args.allow_production,
                "branches": branches, "pause_before": args.pause_before,
                "results": {}, "decisions": [], "attempts": {},
                "failed": False, "failure_reason": None,
            }
        state = graph.invoke(payload, config=config)

        # 处理 interrupt：暂停时保存现场并退出，提示恢复命令
        interrupts = state.get("__interrupt__", []) if isinstance(state, dict) else []
        if interrupts:
            msg = interrupts[0].value if hasattr(interrupts[0], "value") else str(interrupts[0])
            print(f"[已暂停] {msg}", file=sys.stderr)
            print(f"恢复命令: python -m rhea_agent.workflow.run --resume {run_id} "
                  f"--resume-value true", file=sys.stderr)
            return {"run_id": run_id, "paused": True, "interrupt": msg}
        state["run_id"] = run_id
        return state
    finally:
        cm.__exit__(None, None, None) if hasattr(cm, "__exit__") else None


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rhea_agent.workflow.run",
        description=("RHEA UFH1 建库显式工作流（LangGraph）。主链：输入检查 → indent_processing → "
                     "nanoind_eds_merge → data_preprocessing → calc_descriptors "
                     "→ schema_check → 报告；每个工具节点后接确定性 QC 质量门，Fail 即受限重试、"
                     "超限安全终止。默认 shadow 影子模式，不写正式数据。"),
        epilog="""调用示例:
  # 完整主链（影子模式，约 3-4 分钟，merge 约占 2 分钟）
  python -m rhea_agent.workflow.run --sample UFH1

  # 主链 + EBSD 支线
  python -m rhea_agent.workflow.run --sample UFH1 --branches ebsd

  # 中断恢复演示：在 calc_descriptors 前暂停，随后恢复
  python -m rhea_agent.workflow.run --sample UFH1 --pause-before calc_descriptors
  python -m rhea_agent.workflow.run --resume <run_id> --resume-value true

  # 生产模式（写正式库，高风险节点会 interrupt 等待人工确认）
  python -m rhea_agent.workflow.run --sample UFH1 --mode production --allow-production
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--sample", default="UFH1", help="样品名（默认 UFH1）")
    parser.add_argument("--run-id", default=None,
                        help="运行 ID（默认 wf_<时间戳>）；日志与检查点存 runs/<run_id>/")
    parser.add_argument("--branches", default="",
                        help="可选支线，逗号分隔：ebsd（ebsd_import/alignment/features）")
    parser.add_argument("--mode", choices=["shadow", "production"], default="shadow",
                        help="运行模式（默认 shadow；production 会在高风险节点 interrupt 等待人工确认）")
    parser.add_argument("--allow-production", action="store_true",
                        help="人工确认标志：允许 production 模式")
    parser.add_argument("--pause-before", default=None,
                        help="调试：在指定节点前 interrupt（演示中断恢复），如 calc_descriptors")
    parser.add_argument("--resume", default=None,
                        help="恢复指定 run_id 的中断运行（thread_id=run_id）")
    parser.add_argument("--resume-value", default="true",
                        help="interrupt 恢复值：true=批准/继续，false=拒绝（默认 true）")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    state = execute(args)
    summary = {
        "run_id": state.get("run_id"),
        "paused": state.get("paused", False),
        "failed": state.get("failed", False),
        "failure_reason": state.get("failure_reason"),
        "report": state.get("report_path"),
        "steps": {k: v.get("status") for k, v in state.get("results", {}).items()},
        "attempts": state.get("attempts", {}),
    }
    print(json.dumps(sanitize(summary), ensure_ascii=False, indent=2, default=str))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

"""最小 Agent 闭环 CLI。

用法:
    python -m rhea_agent.agent_loop --task "检查 UFH1 数据库有哪些表" --max-steps 5
    python -m rhea_agent.agent_loop --task "..." --run-id my01 --max-steps 10 --total-timeout-s 900

闭环：LLM 选择白名单工具与参数 → Pydantic 校验（非法参数如实回传纠正并计数）
→ 本地受控执行（白名单+守卫+审计）→ 紧凑 ToolResult 摘要回传 → 继续或结束。

限制：--max-steps（默认 10，一次 LLM 请求+其工具调用计一步）、
每工具连续失败上限（注册表 max_retries+1）、--total-timeout-s（默认 1800）。
记录：runs/<run_id>/llm_messages.jsonl（LLM 请求/响应摘要）、
runs/<run_id>/tool_calls.jsonl（工具调用，由 runtime 审计写入）、
runs/<run_id>/loop_summary.json（结束状态、非法参数次数、步数、耗时）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from rhea_agent.llm.client import get_chat_model
from rhea_agent.runtime.audit import PROJECT_ROOT, sanitize
from rhea_agent.runtime.guards import TOOL_REGISTRY
from rhea_agent.tools.adapter import build_langchain_tools

SYSTEM_PROMPT = """你是难熔高熵合金（RHEA）多模态数据库 Agent 的决策核心。
你只能使用提供的注册工具完成确定性科学计算；不得编造、估算或重算任何科学数值。

规则：
1. 先用只读工具（db_inspect / schema_check）了解数据状态，再决定是否调用处理工具。
2. 工具参数必须严格符合其 JSON Schema；参数被拒绝时按错误信息修正后重试。
3. 工具返回 status=Fail 时如实报告，不得虚构成功结果；连续失败达到上限应终止并说明。
4. 只依据工具返回的 qc_metrics 与摘要作判断，不要臆测数据内容。
5. 任务目标达成或无法继续时，用中文给出简明结论（含关键 QC 指标）。"""


def _log_llm(run_dir: Path, record: dict) -> None:
    record["ts"] = datetime.now(timezone.utc).isoformat()
    with (run_dir / "llm_messages.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(sanitize(record), ensure_ascii=False, default=str) + "\n")


def run_agent_loop(task: str, run_id: str, max_steps: int = 10,
                   total_timeout_s: int = 1800) -> dict:
    """执行最小 Agent 闭环，返回运行摘要。"""
    run_dir = PROJECT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    tools = build_langchain_tools(run_id)
    tool_map = {t.name: t for t in tools}
    model = get_chat_model().bind_tools(tools)

    messages: list = [SystemMessage(content=SYSTEM_PROMPT),
                      HumanMessage(content=task)]
    stats = {"task": task, "run_id": run_id, "steps": 0,
             "tool_calls": 0, "invalid_param_calls": 0,
             "per_tool_failures": {}, "llm_requests": 0,
             "finish_reason": None, "final_answer": None}

    t_start = time.monotonic()
    for step in range(1, max_steps + 1):
        if time.monotonic() - t_start > total_timeout_s:
            stats["finish_reason"] = "total_timeout"
            break
        stats["steps"] = step
        stats["llm_requests"] += 1

        response: AIMessage = model.invoke(messages)
        _log_llm(run_dir, {
            "step": step, "direction": "response",
            "content_preview": (response.content or "")[:500],
            "tool_calls": [{"name": tc["name"], "args": tc["args"]}
                           for tc in response.tool_calls],
            "usage": getattr(response, "usage_metadata", None),
        })
        messages.append(response)

        if not response.tool_calls:
            stats["finish_reason"] = "completed"
            stats["final_answer"] = response.content
            break

        for tc in response.tool_calls:
            stats["tool_calls"] += 1
            name, call_id = tc["name"], tc["id"]
            tool = tool_map.get(name)
            fails = stats["per_tool_failures"].get(name, 0)
            max_retries = TOOL_REGISTRY[name].max_retries if name in TOOL_REGISTRY else 0

            if tool is None:
                content = f"错误：工具 {name!r} 不在白名单中，请改用已注册工具。"
                stats["invalid_param_calls"] += 1
            elif fails > max_retries:
                content = (f"错误：工具 {name} 连续失败已达上限（{max_retries + 1} 次），"
                           f"禁止再次调用。请基于已有结果给出结论或说明终止原因。")
            else:
                try:
                    content = tool.invoke(tc["args"])
                    parsed = json.loads(content)
                    if parsed.get("status") == "Fail":
                        stats["per_tool_failures"][name] = fails + 1
                except Exception as exc:
                    # Pydantic 校验失败等：如实回传，供模型纠正
                    stats["invalid_param_calls"] += 1
                    stats["per_tool_failures"][name] = fails + 1
                    content = (f"参数校验/调用失败（请修正参数后重试）："
                               f"{type(exc).__name__}: {str(exc)[:1500]}")
            messages.append(ToolMessage(content=content, tool_call_id=call_id))
    else:
        stats["finish_reason"] = "max_steps_reached"
    if stats["finish_reason"] is None:
        stats["finish_reason"] = "total_timeout"

    stats["duration_s"] = round(time.monotonic() - t_start, 2)
    with (run_dir / "loop_summary.json").open("w", encoding="utf-8") as f:
        json.dump(sanitize(stats), f, ensure_ascii=False, indent=2, default=str)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rhea_agent.agent_loop",
        description="RHEA Agent 最小闭环：LLM 任务 → 白名单工具调用 → 本地执行 → 结果回传 → 继续/结束。",
        epilog="""调用示例:
  # 只读型任务冒烟（推荐首次验证，不触发长耗时工具）
  python -m rhea_agent.agent_loop --task "检查 UFH1 数据库有哪些表，schema 是否一致" --max-steps 5

  # 自定义 run-id 与总超时
  python -m rhea_agent.agent_loop --task "..." --run-id task01 --max-steps 10 --total-timeout-s 900
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--task", required=True, help="高层科研任务描述（自然语言）")
    parser.add_argument("--run-id", default=None,
                        help="运行 ID（默认自动生成 loop_<时间戳>），日志写入 runs/<run_id>/")
    parser.add_argument("--max-steps", type=int, default=10,
                        help="最大步数（一步=一次 LLM 请求+其全部工具调用），默认 10")
    parser.add_argument("--total-timeout-s", type=int, default=1800,
                        help="总超时秒数，默认 1800")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    run_id = args.run_id or time.strftime("loop_%Y%m%d_%H%M%S")
    stats = run_agent_loop(args.task, run_id, args.max_steps, args.total_timeout_s)

    print(json.dumps({k: stats[k] for k in
                      ("run_id", "finish_reason", "steps", "tool_calls",
                       "invalid_param_calls", "llm_requests", "duration_s")},
                     ensure_ascii=False, indent=2))
    print("\n=== 最终回答 ===")
    print(stats.get("final_answer") or "（无，任务未正常完成）")
    return 0 if stats["finish_reason"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())

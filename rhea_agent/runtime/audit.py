"""审计日志：每次工具调用记录到 runs/<run_id>/tool_calls.jsonl。

安全约束：
- 禁止记录密钥、令牌（对参数与结果做脱敏）。
- 路径一律转为相对项目根的形式；项目外路径只记录占位符。
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 项目根（rhea_agent/runtime/audit.py -> 上两级）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{8,}|api[_-]?key|token|secret|password)", re.IGNORECASE
)


def sanitize(value: Any, _depth: int = 0) -> Any:
    """递归脱敏：密钥模式替换为 ***，绝对路径转为项目相对路径。"""
    if _depth > 6:
        return "..."
    if isinstance(value, str):
        if _SECRET_RE.search(value):
            return "***REDACTED***"
        p = Path(value)
        if p.is_absolute():
            try:
                return str(p.resolve().relative_to(PROJECT_ROOT))
            except (ValueError, OSError):
                return "<external-path>"
        return value
    if isinstance(value, dict):
        return {k: ("***REDACTED***" if _SECRET_RE.search(str(k)) else sanitize(v, _depth + 1))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v, _depth + 1) for v in value]
    return value


class AuditLogger:
    """按 run_id 追加 JSONL 审计记录（线程安全）。"""

    _locks: dict[str, threading.Lock] = {}
    _locks_guard = threading.Lock()

    def __init__(self, run_id: str = "default"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
            raise ValueError(f"非法 run_id: {run_id!r}")
        self.run_id = run_id
        self.run_dir = PROJECT_ROOT / "runs" / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "tool_calls.jsonl"
        with self._locks_guard:
            self._lock = self._locks.setdefault(run_id, threading.Lock())

    def log_call(self, tool_name: str, version: str, params: dict[str, Any],
                 result: Any) -> None:
        """记录一次工具调用。result 为 ToolResult（或具同名属性的对象）。"""
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "tool_name": tool_name,
            "version": version,
            "params": sanitize(params),
            "status": getattr(getattr(result, "status", None), "value",
                              getattr(result, "status", "unknown")),
            "duration_s": getattr(result, "duration_s", None),
            "qc_metrics": sanitize(getattr(result, "qc_metrics", {}) or {}),
            "error": sanitize(getattr(result, "error", None).model_dump()
                              if getattr(result, "error", None) else None),
            "artifacts": sanitize(getattr(result, "artifacts", []) or []),
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

"""统一工具结果模型。

所有 rhea_agent.tools 工具返回 ``ToolResult``，供 Agent 控制层路由
（Pass / Warning / Fail）与审计日志记录使用。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class ToolStatus(str, Enum):
    """工具执行状态。Fail 表示失败，Warning 表示完成但 QC 存在告警。"""

    PASS = "Pass"
    WARNING = "Warning"
    FAIL = "Fail"


class ToolError(BaseModel):
    """结构化错误表示。"""

    type: str = Field(description="错误类型（异常类名或错误类别）")
    message: str = Field(description="错误信息（已脱敏，不含密钥/敏感路径）")


class ToolResult(BaseModel):
    """工具统一返回模型。

    Attributes:
        tool_name: 工具注册名。
        version: 工具版本标识。
        status: Pass / Warning / Fail。
        qc_metrics: 确定性 QC 指标字典（由 tools.qc 规则填充）。
        error: 失败时的结构化错误，成功时为 None。
        artifacts: 产出文件路径列表（相对项目根）。
        duration_s: 执行耗时（秒）。
    """

    tool_name: str
    version: str
    status: ToolStatus
    qc_metrics: dict[str, Any] = Field(default_factory=dict)
    error: Optional[ToolError] = None
    artifacts: list[str] = Field(default_factory=list)
    duration_s: float = 0.0

    @classmethod
    def fail(cls, tool_name: str, version: str, exc: BaseException | str,
             duration_s: float = 0.0) -> "ToolResult":
        """从异常构造 Fail 结果。"""
        if isinstance(exc, BaseException):
            err = ToolError(type=type(exc).__name__, message=str(exc)[:2000])
        else:
            err = ToolError(type="Error", message=str(exc)[:2000])
        return cls(tool_name=tool_name, version=version,
                   status=ToolStatus.FAIL, error=err, duration_s=duration_s)

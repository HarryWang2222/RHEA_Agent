"""EBSD 工具公共逻辑：目标库路径校验（tmp/ 副本或人工确认后的正式库）。"""

from __future__ import annotations

from pathlib import Path

from rhea_agent.runtime.audit import PROJECT_ROOT
from rhea_agent.runtime.guards import check_write_path


def check_target_db(db_path: str, allow_production: bool) -> Path:
    """校验目标 DuckDB 写权限。

    - tmp/ 下的副本：直接允许（默认安全路径）；
    - data/database/ 下的正式库：必须 allow_production=True（人工确认门）；
    - 其他位置：按 guards 作用域规则判定。
    """
    p = check_write_path(db_path)
    rel = p.relative_to(PROJECT_ROOT)
    if rel.parts[0] == "data" and not allow_production:
        raise PermissionError(
            f"目标库位于正式目录 {rel}；请先用 tmp/ 副本验证，"
            f"确认后设置 allow_production=true")
    return p

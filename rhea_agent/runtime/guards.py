"""执行守卫：路径作用域检查、工具白名单注册表、超时/重试上限。

路径作用域规则（项目根内）：
- 允许写：output/、tmp/、runs/、sandbox/、cache/、data/database/ 下的 .db
  及 data/database/ 下的派生 parquet/csv 中间文件（*_features.parquet 等）。
- 禁止写：data/ 下其余原始数据目录（NanoInd/EDS/EBSD 原始资产）。
- 影子运行根（tmp/run_*/root/）位于 tmp/ 下，天然允许写。

注意：路径守卫只覆盖出现在工具参数中的路径（如 db_path）。子进程工具
（nanoind_eds_merge 等）的内部写入不经过本守卫，由 runroot/mode 机制控制：
shadow 模式全部写入落在 tmp/run_<run_id>/root/；production 模式按工具注册表
ToolSpec.writes 声明的路径写正式目录（例如 data_preprocessing 写
data/database/ 与 output/figure/），且须经 allow_production 人工确认门。

超时与重试：执行路径一律取 params.timeout_s（显式传入优先）否则取
ToolSpec.timeout_s；重试上限为 ToolSpec.max_retries（工作流节点实施）。
"""

from __future__ import annotations

from pathlib import Path

from .audit import PROJECT_ROOT

# 允许写入的顶层目录（相对项目根）
WRITABLE_TOP_DIRS = ("output", "tmp", "runs", "sandbox", "cache")
# data/ 下允许写入的子路径（相对项目根，前缀匹配）
WRITABLE_DATA_PREFIXES = (
    Path("data/database"),          # .db 与派生中间文件
)


class GuardError(PermissionError):
    """路径作用域或白名单违规。"""


def resolve_in_project(path: str | Path) -> Path:
    """解析为绝对路径并确认位于项目根内，否则抛 GuardError。"""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()
    try:
        p.relative_to(PROJECT_ROOT)
    except ValueError:
        raise GuardError(f"路径越界（项目根之外）: {path}")
    return p


def check_write_path(path: str | Path) -> Path:
    """校验路径允许写入，返回解析后的绝对路径；违规抛 GuardError。"""
    p = resolve_in_project(path)
    rel = p.relative_to(PROJECT_ROOT)
    top = rel.parts[0] if rel.parts else ""
    if top in WRITABLE_TOP_DIRS:
        return p
    if top == "data":
        for prefix in WRITABLE_DATA_PREFIXES:
            try:
                rel.relative_to(prefix)
                return p
            except ValueError:
                continue
        raise GuardError(f"禁止写入原始数据目录: {rel}")
    raise GuardError(f"禁止写入未授权目录: {rel}")


def check_read_path(path: str | Path) -> Path:
    """读路径仅要求位于项目根内（外部读取须由上层显式授权）。"""
    return resolve_in_project(path)


# ---------------- 工具白名单注册表 ----------------

class ToolSpec:
    """工具注册项：名称、版本、默认超时、最大重试、声明的写路径前缀。"""

    def __init__(self, name: str, version: str, timeout_s: int = 600,
                 max_retries: int = 1, writes: tuple[str, ...] = ()):
        self.name = name
        self.version = version
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.writes = writes


TOOL_REGISTRY: dict[str, ToolSpec] = {}


def register_tool(spec: ToolSpec) -> None:
    TOOL_REGISTRY[spec.name] = spec


def get_tool_spec(name: str) -> ToolSpec:
    if name not in TOOL_REGISTRY:
        raise GuardError(f"工具未在白名单注册: {name}")
    return TOOL_REGISTRY[name]

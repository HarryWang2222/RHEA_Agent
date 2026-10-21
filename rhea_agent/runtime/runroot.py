"""影子运行根（shadow runroot）构建器。

目的：在不触碰 data/ 只读资产的前提下重跑流水线脚本。
原脚本以 CWD=<root>/codes_for_rhea 运行，相对路径 ``../data`` 等解析到 <root>/data。
影子根通过目录联接（junction）把只读原始数据挂进来、为可写产出建立真实目录：

    tmp/run_<run_id>/root/
    ├── codes_for_rhea/   # 脚本副本（*.py 顶层）
    ├── configs/          # 配置副本
    ├── data/
    │   ├── NanoInd/<sample>/       -> junction（只读原始）
    │   ├── NanoInd/<sample>_axis/  -> junction（只读原始）
    │   ├── NanoInd/<sample>_mech/  # 真实目录（可写，种子 NanoMech.csv）
    │   ├── EDS/<sample>/           -> junction
    │   ├── EDS/<sample>_raw/       -> junction
    │   ├── EDS/<sample>_rel/       # 真实目录（可写）
    │   ├── EBSD/                   -> junction（只读 .ang/.h5）
    │   └── database/               # 真实目录（可写，种子 <sample>.db 副本）
    ├── output/  cache/  tmp/
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .audit import PROJECT_ROOT

CODES_DIR = PROJECT_ROOT / "codes_for_rhea"
DATA_DIR = PROJECT_ROOT / "data"

# data/ 下以 junction 挂载的只读子路径（相对 data/）
READONLY_JUNCTIONS = (
    "NanoInd/{s}", "NanoInd/{s}_axis", "EDS/{s}", "EDS/{s}_raw", "EBSD",
)
# data/ 下真实创建的可写子路径
WRITABLE_DIRS = ("NanoInd/{s}_mech", "EDS/{s}_rel", "database")
# 需要种子复制的资产（源相对项目根 -> 影子内相对 root）
SEED_FILES = (
    ("data/NanoInd/{s}_mech/NanoMech.csv", "data/NanoInd/{s}_mech/NanoMech.csv"),
    ("data/database/{s}.db", "data/database/{s}.db"),
)


def _make_junction(link: Path, target: Path) -> None:
    """创建 Windows 目录联接（无需管理员权限）。"""
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists():
        return
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        check=True, capture_output=True, text=True,
    )


def build_shadow_runroot(run_id: str, sample: str) -> Path:
    """在 tmp/run_<run_id>/root 构建影子运行根，返回该路径。

    若已存在则复用（幂等）。种子数据库副本命名为 ``<sample>.db``
    （Windows 文件系统大小写不敏感，与脚本期望一致）。
    """
    root = PROJECT_ROOT / "tmp" / f"run_{run_id}" / "root"
    root.mkdir(parents=True, exist_ok=True)

    # 脚本与配置副本（config_loader 通过 __file__ 定位 ../configs）
    codes_dst = root / "codes_for_rhea"
    codes_dst.mkdir(exist_ok=True)
    for f in CODES_DIR.glob("*.py"):
        shutil.copy2(f, codes_dst / f.name)
    configs_dst = root / "configs"
    configs_dst.mkdir(exist_ok=True)
    for name in ("config.json", "elements.json"):
        shutil.copy2(PROJECT_ROOT / "configs" / name, configs_dst / name)

    # data 子树
    for rel in READONLY_JUNCTIONS:
        rel_s = rel.format(s=sample)
        target = DATA_DIR / rel_s
        if target.exists():
            _make_junction(root / "data" / rel_s, target)
    for rel in WRITABLE_DIRS:
        (root / "data" / rel.format(s=sample)).mkdir(parents=True, exist_ok=True)
    for src_rel, dst_rel in SEED_FILES:
        src = PROJECT_ROOT / src_rel.format(s=sample)
        dst = root / dst_rel.format(s=sample)
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    for d in ("output", "cache", "tmp"):
        (root / d).mkdir(exist_ok=True)
    return root


def production_runroot() -> Path:
    """生产模式运行根 = 项目根本身。调用前须经人工确认。"""
    return PROJECT_ROOT

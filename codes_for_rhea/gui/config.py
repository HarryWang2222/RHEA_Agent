"""RHEA GUI 应用程序的配置常量。

所有路径均基于本文件所在位置解析，以确保无论工作目录如何变化，
路径行为始终一致。
"""

from pathlib import Path

# 项目路径 ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_DIR = PROJECT_ROOT / "data" / "database"
OUTPUT_DIR = PROJECT_ROOT / "output"
TMP_DIR = PROJECT_ROOT / "tmp"

# 可视化默认值 ------------------------------------------------------------------
DEFAULT_CMAPS = ["viridis", "plasma", "coolwarm", "turbo", "jet"]
DEFAULT_HEATMAP_ALPHA = 0.6
GRID_RESOLUTION = 200
INTERPOLATION_METHODS = ["linear", "cubic", "nearest"]

# 数据列定义 --------------------------------------------------------------------
ELEMENTS = ["HF", "NB", "TA", "TI", "ZR"]
MECH_FEATURES = ["H", "M", "L", "H/M"]
DEFAULT_COLOR_FIELD = "H"

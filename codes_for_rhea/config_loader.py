"""RHEA_Kimi 项目的配置加载器。

本模块读取 ``../configs`` 目录下的 JSON 配置文件，并提供用于获取
active-sample 设置、EDS/EBSD 对齐参数、流水线超参数以及元素数据的辅助函数。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple


def _config_dir() -> Path:
    """返回项目 ``configs`` 目录的绝对路径。"""
    return Path(__file__).resolve().parent.parent / "configs"


def _config_path() -> Path:
    """返回 ``configs/config.json`` 的绝对路径。"""
    return _config_dir() / "config.json"


def load_config() -> dict[str, Any]:
    """加载并返回主配置文件 ``config.json`` 的字典形式。"""
    path = _config_path()
    # 以 UTF-8 编码打开并读取 JSON 配置
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_elements_data() -> dict[str, Any]:
    """加载并返回 ``elements.json`` 的字典形式。

    文件位置由 ``config["elements_file"]`` 相对于 ``configs`` 目录解析得出。
    """
    config = load_config()
    elements_file = config.get("elements_file", "elements.json")
    path = _config_dir() / elements_file
    # 读取元素数据 JSON 文件
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_active_sample_name() -> str:
    """返回 ``config.json`` 中的 ``active_sample`` 值。"""
    return load_config()["active_sample"]


def get_sample_config(sample_name: str | None = None) -> dict[str, Any]:
    """返回指定 sample 的配置块。

    Parameters
    ----------
    sample_name:
        要查找的 sample 键名。如果为 ``None``，则使用 active sample。

    Raises
    ------
    ValueError
        如果请求的 sample 未在 ``config.json`` 中定义。
    """
    config = load_config()
    if sample_name is None:
        sample_name = config["active_sample"]
    # 检查请求的 sample 是否存在
    if sample_name not in config["samples"]:
        raise ValueError(
            f"Unknown sample '{sample_name}'. Available samples: "
            f"{list(config['samples'].keys())}"
        )
    return config["samples"][sample_name]


def get_alignment_config(
    alignment_type: str, sample_name: str | None = None
) -> dict[str, Any]:
    """返回 ``alignment_type`` 对应的对齐子配置。

    Parameters
    ----------
    alignment_type:
        取值为 ``"eds"`` 或 ``"ebsd"``。
    sample_name:
        要查找的 sample 键名。如果为 ``None``，则使用 active sample。

    Returns
    -------
    dict[str, Any]
        当 ``alignment_type`` 为 ``"eds"`` 时，返回 ``eds`` 配置字典；
        当 ``alignment_type`` 为 ``"ebsd"`` 时，返回 ``ebsd_alignment`` 配置字典，
        包含 ``x_axis_points``、``y_axis_points``、``reverse_x``、``reverse_y`` 字段。

    Raises
    ------
    ValueError
        如果 ``alignment_type`` 不是 ``"eds"`` 或 ``"ebsd"``。
    """
    sample_config = get_sample_config(sample_name)
    if alignment_type == "eds":
        return sample_config["eds"]
    if alignment_type == "ebsd":
        return sample_config["ebsd_alignment"]
    raise ValueError(
        f"Unknown alignment_type '{alignment_type}'. Expected 'eds' or 'ebsd'."
    )


def get_eds_source_config(sample_name: str | None = None) -> dict[str, Any]:
    """返回指定 sample 的 EDS 数据来源配置（``samples.<name>.eds`` 中的 source 相关字段）。

    Parameters
    ----------
    sample_name:
        要查找的 sample 键名。如果为 ``None``，则使用 active sample。

    Returns
    -------
    dict[str, Any]
        包含 ``source``（``"csv"`` 或 ``"spd"``，缺省 ``"csv"``）、
        ``spd_file``（相对 ``data/`` 的 .spd 文件路径）、
        ``element_lines``（元素列名 → hyperspy 谱线名映射，缺省为
        Hf-Nb-Ta-Ti-Zr 体系的默认 Lα/Kα 谱线）、
        ``spd_orientation``（``.spd`` 路径的方向校正标志，
        缺省 ``transpose``/``flip_x``/``flip_y`` 全为 ``False``）、
        ``spd_energy_calib``（``{"offset", "scale"}`` 能量轴标定，
        单位 keV，缺失谱元数据的 .spd 必需，正常文件无需配置，缺省 ``None``）、
        ``spd_extraction_method``（元素图提取方法 ``"roi"``/``"roi_bg"``/``"unmix"``/
        ``"unmix_zaf"``，缺省 ``"roi"``）、
        ``spd_resolution_mnka``（探测器能量分辨率，Mn Kα FWHM，单位 eV，
        缺省 ``130.0``；显式提供时优先于 .spd 元数据——元数据缺失时补设，
        与元数据不一致时覆盖并打印提示）、
        ``spd_zaf``（eZAF 定量标定块 ``live_time_s``/``kratio``/``wt``/``Z``/``A``/``F``，
        绑定采集仪器、加速电压与参考谱区，仅供 ``method="unmix_zaf"`` 使用，
        缺省 ``None``）的字典。
    """
    sample_config = get_sample_config(sample_name)
    eds_cfg = sample_config.get("eds") or {}
    default: dict[str, Any] = {
        "source": "csv",
        "spd_file": None,
        "element_lines": {
            "HF": "Hf_La",
            "NB": "Nb_La",
            "TA": "Ta_La",
            "TI": "Ti_Ka",
            "ZR": "Zr_La",
        },
        "spd_orientation": {"transpose": False, "flip_x": False, "flip_y": False},
        "spd_energy_calib": None,
        "spd_extraction_method": "roi",
        "spd_resolution_mnka": 130.0,
        "spd_zaf": None,
    }
    # 逐字段合并缺省值，保持向后兼容（旧配置缺少这些字段时行为不变）
    result = dict(default)
    for key in ("source", "spd_file", "element_lines", "spd_energy_calib",
                "spd_extraction_method", "spd_resolution_mnka", "spd_zaf"):
        if eds_cfg.get(key) is not None:
            result[key] = eds_cfg[key]
    result["spd_orientation"] = {
        **default["spd_orientation"],
        **(eds_cfg.get("spd_orientation") or {}),
    }
    return result


def get_nanoind_axis_config(sample_name: str | None = None) -> dict[str, Any]:
    """返回指定 sample 的 ``nanoind_axis`` 子配置。"""
    return get_sample_config(sample_name)["nanoind_axis"]


def get_ebsd_features_config(sample_name: str | None = None) -> dict[str, Any]:
    """返回指定样品的 ``ebsd_features`` 配置块。

    Parameters
    ----------
    sample_name:
        要查找的 sample 键名。如果为 ``None``，则使用 active sample。

    Returns
    -------
    dict[str, Any]
        ``ebsd_features`` 配置字典。若样品未配置该块，则返回全局默认值。
    """
    sample_config = get_sample_config(sample_name)
    default: dict[str, Any] = {
        "enabled_extractors": ["orientation"],
        "k_neighbors": 1,
        "max_distance_um": None,
        "symmetry": "cubic",
        "euler_in_degrees": True,
    }
    return {**default, **(sample_config.get("ebsd_features") or {})}


def get_pipeline_config() -> dict[str, Any]:
    """返回全局 ``pipeline`` 配置块。"""
    return load_config()["pipeline"]


def get_element_properties() -> Tuple[
    Dict[str, Any], Dict[Tuple[str, str], float], Dict[str, float], Dict[str, str]
]:
    """返回 ``Property_calc`` 使用的元素属性映射。

    Returns
    -------
    element_properties:
        将元素符号（例如 ``"Hf"``）映射到 ``ElementProperties`` dataclass 实例的字典。
    binary_mix_enthalpy:
        将排序后的元素符号对映射到二元混合焓值（kJ/mol）的字典。
    atomic_weights:
        将大写列名（例如 ``"HF"``）映射到原子量的字典。
    column_to_symbol:
        将大写列名映射到带大小写的元素符号的字典。
    """
    from Property_calc import ElementProperties

    data = load_elements_data()

    # 构建元素属性字典
    properties: Dict[str, Any] = {}
    for symbol, props in data["properties"].items():
        properties[symbol] = ElementProperties(**props)

    # 构建二元混合焓字典
    binary_mix_enthalpy: Dict[Tuple[str, str], float] = {}
    for pair_key, value in data["binary_mix_enthalpy"].items():
        parts = pair_key.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid binary pair key: {pair_key!r}")
        pair = tuple(sorted(parts))
        binary_mix_enthalpy[pair] = value

    # 复制原子量与列名映射
    atomic_weights: Dict[str, float] = dict(data["atomic_weights"])
    column_to_symbol: Dict[str, str] = dict(data["column_to_symbol"])

    return properties, binary_mix_enthalpy, atomic_weights, column_to_symbol

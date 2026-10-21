"""
EDS_raw_processing.py
=====================
EDS 原始谱图文件（EDAX .spd）处理模块。

功能：
- 使用 hyperspy / exspy 直接读取 EDAX .spd 原始谱图文件（spectrum image）
- 从谱图元数据中提取空间标定（像素尺寸、扫描场宽）
- 基于特征 X 射线谱线强度提取元素分布图（如 Hf_La、Nb_La、Ta_La、Ti_Ka、Zr_La）
- 输出与 EDS_processing.read_eds_folder_simple 完全对齐的
  (element_list, eds_data, field_width_mm)，eds_data 矩阵形状约定为 (rows_y, cols_x)
- 可将提取的元素分布图导出为与现有 EDS CSV 相同的格式（缓存与交叉比对用）

主要函数：
- load_spd_signal: 读取 .spd 为 hyperspy EDS spectrum image 信号
- get_spatial_calib: 从导航轴元数据计算扫描场宽 field_width_mm
- extract_element_maps: 按谱线强度提取元素分布图
- load_eds_from_spd: 组合入口（读取 + 标定 + 元素图 + 方向校正）
- export_element_csvs: 导出为与 EDAX  CSV 导出一致的格式

命令行调用示例（调试入口）：
    # 使用 config.json 中 test 样品的 element_lines / spd_orientation 配置
    python EDS_raw_processing.py --spd ../data/EDS/test_raw/test.spd --sample test

    # 显式指定谱线与方向校正，并导出 CSV 到 tmp 目录
    python EDS_raw_processing.py --spd ../data/EDS/test_raw/test.spd \
        --lines HF=Hf_La NB=Nb_La TA=Ta_La TI=Ti_Ka ZR=Zr_La \
        --fallback-field-width 0.3077 --flip-y \
        --export-csv --out-dir ../tmp/spd_debug

依赖：hyperspy、exspy（读取 EDAX .spd/.spc 需要 exspy 提供的 EDS 信号类型与谱线数据库）。
"""

import argparse
import os
import sys

import numpy as np

# 能量邻近谱线提醒表（keV），用于提示潜在的谱线重叠干扰
_LINE_ENERGY_KEV = {
    "Nb_La": 2.166,
    "Zr_La": 2.042,
    "Hf_La": 7.899,
    "Ta_La": 8.146,
    "Ti_Ka": 4.511,
}

# 常见长度单位到 mm 的换算
_UNIT_TO_MM = {
    "mm": 1.0,
    "µm": 1e-3,   # U+00B5 micro sign
    "μm": 1e-3,   # U+03BC 希腊字母 mu
    "um": 1e-3,
    "nm": 1e-6,
    "pm": 1e-9,
}


def load_spd_signal(file_path, lazy=False, energy_calib=None, resolution_mnka=None):
    """
    读取 EDAX .spd 原始谱图文件为 hyperspy EDS spectrum image 信号。

    参数：
    - file_path: .spd 文件路径
    - lazy: 是否使用 dask 惰性加载（默认 False）。GB 级大文件建议设为 True，
      元素图在 extract_element_maps 中按块计算，避免一次性占满内存
    - energy_calib: dict {'offset', 'scale'}（单位 keV）。当 .spd 缺失谱元数据
      （能量轴单位 undefined）时必需，用于覆盖 hyperspy 的占位标定；
      元数据齐全的正常文件无需提供
    - resolution_mnka: 探测器能量分辨率（Mn Kα 的 FWHM，单位 eV，默认 None）。
      显式提供时优先于元数据：元数据缺失时补设，与元数据不一致时覆盖并打印提示；
      为 None 时保留元数据原值。roi_bg / unmix / unmix_zaf 提取方法依赖该元数据

    返回：
    - signal: hyperspy EDSSpectrum 信号（两个导航轴 + 一个信号轴）

    异常：
    - FileNotFoundError: 文件不存在
    - ValueError: 文件不是二维谱图（spectrum image）或不含 EDS 信号
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 .spd 文件: {file_path}")

    import hyperspy.api as hs

    signal = hs.load(file_path, lazy=lazy)
    # hs.load 可能返回信号列表（文件中包含多个信号时取第一个谱图信号）
    if isinstance(signal, list):
        candidates = [s for s in signal if s.axes_manager.signal_dimension == 1]
        if not candidates:
            raise ValueError(
                f"{file_path} 中未找到一维谱信号，包含信号: "
                f"{[s.metadata.General.title for s in signal]}"
            )
        if len(candidates) > 1:
            print(f"警告: {file_path} 包含多个谱信号，使用第一个: "
                  f"{candidates[0].metadata.General.title}")
        signal = candidates[0]

    # 校验信号维度：必须是两个导航轴 + 一个信号轴的 spectrum image
    nav_dim = signal.axes_manager.navigation_dimension
    sig_dim = signal.axes_manager.signal_dimension
    if nav_dim != 2 or sig_dim != 1:
        raise ValueError(
            f"期望 EDS spectrum image（2 个导航轴 + 1 个信号轴），"
            f"实际导航轴={nav_dim}、信号轴={sig_dim}，文件: {file_path}"
        )

    # 校验信号类型为 EDS（hyperspy 中为 'EDS_SEM' / 'EDS_TEM'）
    signal_type = signal.metadata.Signal.signal_type or ""
    if "EDS" not in signal_type.upper():
        raise ValueError(
            f"信号类型 '{signal_type}' 不是 EDS 谱图，文件: {file_path}"
        )

    # 部分 .spd 缺少谱元数据，能量轴单位为 undefined，会导致 set_elements/add_lines 失败；
    # 此时必须提供 energy_calib 外部标定，否则抛错，避免静默产出错误的元素图
    energy_axis = signal.axes_manager.signal_axes[0]
    if not isinstance(energy_axis.units, str) \
            or energy_axis.units.strip() not in ("eV", "keV"):
        if energy_calib is None:
            raise ValueError(
                f".spd 文件 {file_path} 缺失谱元数据（能量轴单位为 {energy_axis.units}），"
                f"无法确定通道-能量对应关系。请提供 energy_calib={{'offset': ..., 'scale': ...}}"
                f"（单位 keV，可通过总计数谱峰位与已知谱线能量比对确定），"
                f"或在 config 中配置 spd_energy_calib"
            )
        # 元数据缺失时 scale/offset 为 hyperspy 占位值（1.0），用外部标定覆盖
        print(f"警告: .spd 能量轴单位缺失（{energy_axis.units}），按 EDAX 惯例补设为 'keV'")
        energy_axis.units = "keV"
        energy_axis.scale = float(energy_calib["scale"])
        energy_axis.offset = float(energy_calib["offset"])
        print(f"警告: 能量轴标定由外部参数提供: offset={energy_calib['offset']} keV, "
              f"scale={energy_calib['scale']} keV/通道")

    # 能量分辨率元数据（Mn Kα FWHM）：显式参数优先于元数据（config/CLI 显式
    # 提供时以参数为准并打印提示）；参数为 None 时保留元数据原值
    if resolution_mnka is not None:
        meta_res = _read_resolution_mnka(signal)
        if meta_res is None:
            signal.set_microscope_parameters(energy_resolution_MnKa=float(resolution_mnka))
            print(f"提示: energy_resolution_MnKa 元数据缺失，已按参数补设为 "
                  f"{float(resolution_mnka)} eV")
        elif abs(meta_res - float(resolution_mnka)) > 1e-6:
            signal.set_microscope_parameters(energy_resolution_MnKa=float(resolution_mnka))
            print(f"提示: energy_resolution_MnKa 按显式参数 {float(resolution_mnka)} eV "
                  f"覆盖元数据值 {meta_res} eV")

    return signal


def _read_resolution_mnka(signal):
    """读取信号的 energy_resolution_MnKa（eV）；缺失或 Undefined 时返回 None。"""
    res = None
    for inst in ("SEM", "TEM"):
        try:
            res = signal.metadata.Acquisition_instrument[inst].Detector.EDS.energy_resolution_MnKa
        except (AttributeError, KeyError):
            continue
        if res is not None:
            break
    # hyperspy 元数据缺失时为 Undefined 对象，非数值
    if not isinstance(res, (int, float)):
        return None
    return float(res)


def get_spatial_calib(signal, fallback_field_width_mm=None):
    """
    从信号导航轴元数据计算扫描场宽 field_width_mm（横向 x 方向）。

    取 navigation_axes[0]（hyperspy 约定 index_in_axes_manager=0 为 x 轴，
    对应数组最后一个轴）的 scale 与 size 计算物理宽度；
    当元数据缺失或单位为像素时，回退到 fallback_field_width_mm 并打印警告。

    参数：
    - signal: hyperspy EDS spectrum image 信号
    - fallback_field_width_mm: 元数据不可用时的回退场宽（单位 mm）

    返回：
    - field_width_mm: 横向 x 方向扫描宽度（单位 mm）
    """
    # hyperspy 约定：navigation_axes 按 index_in_axes_manager 排序，
    # 第 0 个为 x 轴（水平方向，对应数组最后一个轴），第 1 个为 y 轴
    x_axis = signal.axes_manager.navigation_axes[0]
    # 元数据缺失时 units 可能是 hyperspy 的 _Undefined 对象，统一转字符串处理
    unit = x_axis.units if isinstance(x_axis.units, str) else ""
    unit = unit.strip()
    scale = x_axis.scale

    if unit in _UNIT_TO_MM and scale is not None:
        field_width_mm = float(scale) * x_axis.size * _UNIT_TO_MM[unit]
        # 控制台可能为非 UTF-8 编码（如 GBK），µ 符号会导致打印异常，显示时替换为 u
        unit_disp = unit.replace("µ", "u")
        print(f"从 .spd 元数据读取空间标定: 像素尺寸 {scale} {unit_disp}，"
              f"x 方向 {x_axis.size} 像素，field_width = {field_width_mm:.6f} mm")
        return field_width_mm

    # 元数据缺失或单位为像素，回退
    if fallback_field_width_mm is None:
        raise ValueError(
            f".spd 导航轴缺少物理标定（unit='{unit}', scale={scale}），"
            f"且未提供 fallback_field_width_mm"
        )
    print(f"警告: .spd 导航轴单位为 '{unit}'（scale={scale}），无法直接得到物理场宽，"
          f"回退到配置值 field_width_mm = {fallback_field_width_mm} mm")
    return float(fallback_field_width_mm)


def extract_element_maps(signal, element_lines, method="roi", unmix_bg_mode="model",
                         zaf_cfg=None):
    """
    基于特征 X 射线谱线强度提取元素分布图。

    参数：
    - signal: hyperspy EDS spectrum image 信号
    - element_lines: dict，元素列名（如 'HF'）➔ hyperspy 谱线名（如 'Hf_La'）
    - method: 提取方法（默认 'roi'）：
      - 'roi': 纯窗口积分（get_lines_intensity 默认行为，无背底扣除）；
      - 'roi_bg': 侧窗平均背底扣除（estimate_background_windows +
        get_lines_intensity(background_windows=...)）。警示：低剂量面扫
        （~14 计数/像素量级）下背底扣除会产生大量负像素，破坏 at.%
        行归一化，不推荐定量使用；
      - 'unmix': 背底建模 + 逐像素 NNLS 解混（所有簇统一走 NNLS，重叠簇
        同时分离各元素峰；输出已换算为主线积分计数，见 _unmix_cluster）；
      - 'unmix_zaf': 在 unmix 计数图基础上做 eZAF 定量修正（_quantify_ezaf），
        返回逐像素 at.% 图（float，行和≈100，零计数像素为 NaN）。
        需要 zaf_cfg 标定块（绑定采集仪器与加速电压）。
    - unmix_bg_mode: unmix 的背底处理方式（默认 'model'）：
      - 'model': 设计矩阵中加入常数列与正/负斜率列，NNLS 联合拟合；
      - 'presub': 先用簇窗口两侧侧窗线性插值扣除背底，再只对峰模板做 NNLS。
    - zaf_cfg: dict，eZAF 标定块（live_time_s/kratio/wt/Z/A/F，见 config 的
      samples.<name>.eds.spd_zaf），仅 method='unmix_zaf' 时使用；
      method='unmix_zaf' 且 zaf_cfg 为 None 时抛 ValueError。

    返回：
    - eds_data: dict，元素列名 ➔ 元素分布矩阵 (np.array)，形状为 (rows_y, cols_x)
    """
    elements = []
    line_names = []
    for elem, line in element_lines.items():
        symbol = line.split("_")[0]
        if symbol not in elements:
            elements.append(symbol)
        line_names.append(line)

    # 对能量邻近的谱线打印提醒（谱峰重叠可能导致串扰）
    energies = [_LINE_ENERGY_KEV.get(ln) for ln in line_names]
    for i in range(len(line_names)):
        for j in range(i + 1, len(line_names)):
            if energies[i] is not None and energies[j] is not None \
                    and abs(energies[i] - energies[j]) < 0.3:
                print(f"提醒: 谱线 {line_names[i]} ({energies[i]} keV) 与 "
                      f"{line_names[j]} ({energies[j]} keV) 能量邻近，"
                      f"可能存在谱峰重叠，请检查提取结果")

    signal.set_elements(elements)
    signal.add_lines(line_names)

    if method == "roi":
        intensity_signals = signal.get_lines_intensity(line_names)
    elif method == "roi_bg":
        # 侧窗平均背底扣除需要能量分辨率元数据估计峰宽
        _require_resolution_mnka(signal, method)
        background_windows = signal.estimate_background_windows()
        intensity_signals = signal.get_lines_intensity(
            line_names, background_windows=background_windows)
    elif method == "unmix":
        return _extract_unmix(signal, element_lines, elements, unmix_bg_mode)
    elif method == "unmix_zaf":
        if zaf_cfg is None:
            raise ValueError(
                "method='unmix_zaf' 需要 zaf_cfg 标定块"
                "（live_time_s/kratio/wt/Z/A/F，见 config 的 "
                "samples.<name>.eds.spd_zaf），当前为 None")
        counts_maps = _extract_unmix(signal, element_lines, elements, unmix_bg_mode)
        atpct_maps, _ = _quantify_ezaf(counts_maps, zaf_cfg)
        return atpct_maps
    else:
        raise ValueError(
            f"未知的提取方法 method='{method}'，"
            f"可选: 'roi' / 'roi_bg' / 'unmix' / 'unmix_zaf'")

    eds_data = {}
    for elem, int_sig in zip(element_lines.keys(), intensity_signals):
        # 谱线强度图形状为 (rows_y, cols_x)（对应数组轴 (nav_y, nav_x)）；
        # 惰性加载（dask）时在此按块计算为内存数组
        data = int_sig.data
        if hasattr(data, "compute"):
            data = data.compute()
        eds_data[elem] = np.asarray(data)
        print(f"元素 {elem} ({element_lines[elem]}): "
              f"shape={eds_data[elem].shape}, "
              f"min={eds_data[elem].min():.1f}, max={eds_data[elem].max():.1f}, "
              f"mean={eds_data[elem].mean():.2f}")

    return eds_data


def _require_resolution_mnka(signal, method):
    """读取 energy_resolution_MnKa（eV）；缺失时对 roi_bg/unmix 抛清晰错误。"""
    res = _read_resolution_mnka(signal)
    if res is None:
        raise ValueError(
            f"提取方法 method='{method}' 需要 energy_resolution_MnKa 元数据（用于估计峰宽/"
            f"背底窗口），但当前信号缺失。请通过 resolution_mnka 参数"
            f"（或 config 的 spd_resolution_mnka）提供"
        )
    return res


def _line_energy_kev(line_name):
    """从 exspy 谱线数据库查询谱线能量（keV）。"""
    from exspy.material import elements as elements_db
    symbol, line = line_name.split("_")
    lines = getattr(elements_db, symbol).Atomic_properties.Xray_lines.as_dictionary()
    return float(lines[line]["energy (keV)"])


def _element_lines_in_window(symbol, win_lo, win_hi, min_weight=0.005):
    """查询元素在能量窗口 [win_lo, win_hi]（keV）内的所有谱线（能量 + 相对强度权重）。"""
    from exspy.material import elements as elements_db
    lines = getattr(elements_db, symbol).Atomic_properties.Xray_lines.as_dictionary()
    result = []
    for name, props in lines.items():
        e = float(props["energy (keV)"])
        w = float(props["weight"])
        if win_lo <= e <= win_hi and w >= min_weight:
            result.append((e, w))
    return result


def _fwhm_kev(resolution_mnka_ev, energy_kev):
    """按 Fiori & Newbury 公式由 Mn Kα 分辨率推算任意能量处的峰宽（keV）。

    优先调用 exspy 的 get_FWHM_at_Energy（当前位于私有模块
    exspy._misc.eds.utils，未来版本可能重构）；不可用时回退到本模块
    按同一公式（Fiori & Newbury, SEM/1978；系数 2.5，Mn Kα=5.8987 keV）
    的实现，数值与 exspy 版完全一致，回退时打印一次性警告。
    """
    try:
        from exspy._misc.eds.utils import get_FWHM_at_Energy
    except ImportError:
        get_FWHM_at_Energy = None
    if get_FWHM_at_Energy is not None:
        return float(get_FWHM_at_Energy(resolution_mnka_ev, energy_kev))
    if not _fwhm_kev._warned:
        print("警告: 无法从 exspy 导入 get_FWHM_at_Energy（私有模块已变更？），"
              "回退到内置 Fiori & Newbury 公式计算峰宽")
        _fwhm_kev._warned = True
    import math
    fwhm_ev2 = 2.5 * (energy_kev - 5.8987) * 1000.0 + resolution_mnka_ev ** 2
    return math.sqrt(fwhm_ev2) / 1000.0


_fwhm_kev._warned = False


def _build_line_clusters(signal, element_lines, resolution_mnka, windows_width=2.0):
    """
    按积分窗口交集把目标谱线聚簇（窗口定义与 estimate_integration_windows 一致：
    E ± windows_width * FWHM / 2）。

    返回：list of dict，每个簇含 'targets'（[(elem, line, E, fwhm), ...]）与
    'win'（簇窗口 [lo, hi]，keV）。
    """
    items = []
    for elem, line in element_lines.items():
        e = _line_energy_kev(line)
        fwhm = _fwhm_kev(resolution_mnka, e)
        det = windows_width * fwhm / 2.0
        items.append({"elem": elem, "line": line, "E": e, "fwhm": fwhm,
                      "lo": e - det, "hi": e + det})

    # 按窗口左端排序，合并有交集的窗口
    items.sort(key=lambda d: d["lo"])
    clusters = []
    for it in items:
        if clusters and it["lo"] <= clusters[-1]["win"][1]:
            clusters[-1]["targets"].append(it)
            clusters[-1]["win"][1] = max(clusters[-1]["win"][1], it["hi"])
        else:
            clusters.append({"targets": [it], "win": [it["lo"], it["hi"]]})
    return clusters


def _sum_spectrum(signal):
    """计算全图总和谱（dask 惰性信号分块求和），返回 (能量轴数组, 总计数数组)。"""
    total = signal.sum(axis=list(signal.axes_manager.navigation_axes))
    data = total.data
    if hasattr(data, "compute"):
        data = data.compute()
    return total.axes_manager.signal_axes[0].axis.copy(), np.asarray(data, dtype=float)


def _measure_cluster_overlap(energies, counts, cluster, resolution_mnka):
    """
    用总和谱实测重叠簇的峰谷比：谷值（两主峰间最小值）/ 较低峰高（扣除窗口端点均值为背底）。

    返回峰谷比（0~1+）；>0.5 视为显著重叠。仅用于多谱线簇的判定与报告。
    """
    targets = cluster["targets"]
    if len(targets) < 2:
        return 0.0
    e_sorted = sorted(t["E"] for t in targets)
    lo, hi = cluster["win"]
    pad = targets[0]["fwhm"]
    mask = (energies >= lo - pad) & (energies <= hi + pad)
    e = energies[mask]
    c = counts[mask]
    if e.size < 5:
        return 1.0
    # 以窗口内计数的 10% 分位数估计背底（对窗口边缘的弱谱线尾巴鲁棒）
    bg = float(np.percentile(c, 10))
    # 各主峰高（理论峰位附近 ±0.3 FWHM 内的最大值）
    peaks = []
    for t in targets[:2] if len(targets) == 2 else targets:
        fwhm = t["fwhm"]
        pm = (e >= t["E"] - 0.3 * fwhm) & (e <= t["E"] + 0.3 * fwhm)
        peaks.append(float(c[pm].max() - bg) if pm.any() else 0.0)
    # 谷值取能量最低与最高两主峰之间
    vm = (e >= e_sorted[0]) & (e <= e_sorted[-1])
    valley = float(c[vm].min() - bg) if vm.any() else 0.0
    lower_peak = max(min(peaks[0], peaks[-1]), 1e-9)
    return max(valley, 0.0) / lower_peak


def _build_design_matrix(energies, symbols, fit_lo, fit_hi, resolution_mnka,
                         bg_mode="model"):
    """
    构建簇窗口内的解混设计矩阵。

    每元素一列：该元素窗口内所有谱线按线库相对强度加权的高斯模板叠加
    （高斯面积 = 权重，故主线条目权重 1.0 时振幅近似等于主线计数）。
    bg_mode='model' 时追加常数列与正/负斜率列（NNLS 要求非负系数，斜率拆两列）。

    返回：(A (n_ch, n_cols), col_names)
    """
    e = np.asarray(energies, dtype=float)
    cols = []
    col_names = []
    for sym in symbols:
        template = np.zeros_like(e)
        for line_e, w in _element_lines_in_window(sym, fit_lo, fit_hi):
            sigma = _fwhm_kev(resolution_mnka, line_e) / 2.3548
            template += w * np.exp(-0.5 * ((e - line_e) / sigma) ** 2) \
                / (sigma * np.sqrt(2 * np.pi))
        if template.max() > 0:
            cols.append(template)
            col_names.append(sym)
    if bg_mode == "model":
        cols.append(np.ones_like(e))
        col_names.append("_bg_const")
        x = (e - e.mean())
        x = x / (np.abs(x).max() + 1e-12)
        cols.append(np.clip(x, 0, None))
        col_names.append("_bg_slope+")
        cols.append(np.clip(-x, 0, None))
        col_names.append("_bg_slope-")
    return np.column_stack(cols), col_names


def _nnls_batched_exact(A, Y):
    """
    批量精确 NNLS（子集枚举法的干净实现）。

    A: (m, n)，Y: (p, m)，返回 X: (p, n)。列数 ≤ 6 时最多 63 个子集，
    向量化求解足够快；已用 scipy.optimize.nnls 抽样对照验证一致。
    """
    n = A.shape[1]
    p = Y.shape[0]
    y_norm2 = (Y ** 2).sum(axis=1)
    best_res = np.full(p, np.inf)
    best_x = np.zeros((p, n))
    tol = 1e-10

    for bits in range(1, 1 << n):
        cols = [j for j in range(n) if (bits >> j) & 1]
        As = A[:, cols]
        AtA = As.T @ As
        if np.linalg.matrix_rank(AtA, tol=1e-12) < len(cols):
            continue
        yA = Y @ As
        Xs = np.linalg.solve(AtA, yA.T).T
        valid = (Xs >= -tol).all(axis=1)
        if not valid.any():
            continue
        res = y_norm2 - (Xs * yA).sum(axis=1)
        better = valid & (res < best_res)
        if better.any():
            # 先清零对应行再写入选中列，避免残留
            best_x[better] = 0.0
            best_res[better] = res[better]
            for j, c in enumerate(cols):
                best_x[better, c] = np.clip(Xs[better, j], 0, None)
    return best_x


def _unmix_cluster(signal, cluster, symbols, resolution_mnka, bg_mode="model",
                   block_rows=64):
    """
    对重叠峰簇做逐像素线性解混（背底建模 + NNLS）。

    从（可为 lazy 的）信号中只切片簇能量窗口内通道，按导航轴分块求解：
    - 拟合窗口 = 簇窗口向两侧各扩展 1 倍边缘谱线 FWHM；
    - 设计矩阵 = 各元素在窗口内全部谱线的加权高斯模板（+ 背底列，bg_mode='model'）；
    - bg_mode='presub' 时改用窗口两侧各 3 倍 FWHM 侧窗线性插值预扣背底；
    - 逐像素精确 NNLS（_nnls_batched_exact，子集枚举）。

    NNLS 振幅以"模板连续积分为谱线权重"为量纲（主线的离散列和 ≈ 1/ΔE），
    并非计数；返回前按主线高斯的离散列和换算为主线积分计数，使输出与
    roi / roi_bg（get_lines_intensity 窗口积分计数）量纲一致，可直接做 at.% 归一化。

    返回：dict，簇内目标元素列名 ➔ 主线计数矩阵 (rows_y, cols_x)。
    """
    units = signal.axes_manager.signal_axes[0].units
    to_axis = 1000.0 if units == "eV" else 1.0  # keV ➔ 轴单位

    targets = cluster["targets"]
    lo, hi = cluster["win"]
    pad_left = targets[0]["fwhm"]
    pad_right = targets[-1]["fwhm"]
    fit_lo, fit_hi = lo - pad_left, hi + pad_right
    tnames = [t["line"] for t in targets]
    print(f"  解混簇 {tnames}: 拟合窗口 [{fit_lo:.3f}, {fit_hi:.3f}] keV, "
          f"背底方式={bg_mode}")

    # 只读取拟合窗口（presub 还需两侧侧窗）内通道，避免全谱入内存
    side = 3.0 * max(pad_left, pad_right)
    read_lo, read_hi = fit_lo, fit_hi
    if bg_mode == "presub":
        read_lo, read_hi = fit_lo - side, fit_hi + side
    sub = signal.isig[read_lo * to_axis: read_hi * to_axis]
    axis_e = sub.axes_manager.signal_axes[0].axis / to_axis  # 转回 keV
    fit_mask = (axis_e >= fit_lo) & (axis_e <= fit_hi)

    if bg_mode == "presub":
        left_mask = (axis_e >= read_lo) & (axis_e < fit_lo)
        right_mask = (axis_e > fit_hi) & (axis_e <= read_hi)
        A, col_names = _build_design_matrix(axis_e[fit_mask], symbols, fit_lo, fit_hi,
                                            resolution_mnka, bg_mode="none")
    else:
        A, col_names = _build_design_matrix(axis_e[fit_mask], symbols, fit_lo, fit_hi,
                                            resolution_mnka, bg_mode=bg_mode)

    data = sub.data  # (rows_y, cols_x, n_ch)，可能为 dask 数组
    rows_y, cols_x = sub.axes_manager.navigation_shape[1], sub.axes_manager.navigation_shape[0]
    result = {t["elem"]: np.zeros((rows_y, cols_x)) for t in targets}

    for y0 in range(0, rows_y, block_rows):
        y1 = min(y0 + block_rows, rows_y)
        block = data[y0:y1]
        if hasattr(block, "compute"):
            block = block.compute()
        block = np.asarray(block, dtype=float)  # (dy, nx, n_ch)
        dy, nx, _ = block.shape

        if bg_mode == "presub":
            # 侧窗均值线性插值背底并预扣
            bl = block[:, :, left_mask].mean(axis=2)
            br = block[:, :, right_mask].mean(axis=2)
            e_l = axis_e[left_mask].mean()
            e_r = axis_e[right_mask].mean()
            e_fit = axis_e[fit_mask]
            frac = (e_fit - e_l) / (e_r - e_l)
            Y = block[:, :, fit_mask] - (bl[:, :, None] * (1 - frac)
                                         + br[:, :, None] * frac)
        else:
            Y = block[:, :, fit_mask]

        X = _nnls_batched_exact(A, Y.reshape(-1, Y.shape[2]))
        X = X.reshape(dy, nx, -1)
        for t in targets:
            c = col_names.index(t["line"].split("_")[0])  # 设计矩阵列名是元素符号
            # 振幅 ➔ 主线积分计数：乘以主线单位权重高斯在拟合窗口内的离散列和
            sigma = t["fwhm"] / 2.3548
            g_main = np.exp(-0.5 * ((axis_e[fit_mask] - t["E"]) / sigma) ** 2) \
                / (sigma * np.sqrt(2 * np.pi))
            result[t["elem"]][y0:y1] = X[:, :, c] * g_main.sum()

    return result


def _extract_unmix(signal, element_lines, symbols, bg_mode="model"):
    """
    unmix 提取主流程：聚簇 → 总和谱实测重叠判定（仅作诊断报告）→
    所有簇统一走逐像素 NNLS 解混（_unmix_cluster）。

    设计说明：低剂量面扫（每像素十计数量级）下 roi_bg 的侧窗背底扣除会使
    大量像素出现负计数，行归一化 at.% 被近零/负分母放大到不可用；NNLS 的
    非负约束天然避免该问题，且单元素簇的 NNLS（元素列 + 背底列）与
    roi_bg 作用等价但更稳健，因此统一走解混路径。

    注意：设计矩阵只建模 element_lines 中的目标元素。拟合窗口内若存在
    未建模的非目标元素峰（换合金体系时如 O_Ka、Mo_La 等），其计数会被
    错误分摊到目标元素列或背底列，污染解混结果；更换体系时应先检查
    总和谱（_sum_spectrum）确认各拟合窗口内无未建模峰。
    """
    resolution = _require_resolution_mnka(signal, "unmix")
    clusters = _build_line_clusters(signal, element_lines, resolution)
    print(f"谱线聚簇结果（分辨率 {resolution:.0f} eV）:")
    for cl in clusters:
        print(f"  簇 {[t['line'] for t in cl['targets']]}: "
              f"窗口 [{cl['win'][0]:.3f}, {cl['win'][1]:.3f}] keV")

    # 总和谱用于重叠显著性实测（只做一次，结果供诊断报告）
    energies, counts = _sum_spectrum(signal)

    eds_data = {}
    for cl in clusters:
        lines = [t["line"] for t in cl["targets"]]
        if len(cl["targets"]) > 1:
            ratio = _measure_cluster_overlap(energies, counts, cl, resolution)
            print(f"  簇 {lines} 总和谱峰谷比 = {ratio:.2f}"
                  f"（{'显著重叠' if ratio > 0.5 else '重叠不显著'}，统一执行 NNLS 解混）")
        else:
            print(f"  单元素簇 {lines}：按单元素 NNLS（元素列+背底列）提取")
        amps = _unmix_cluster(signal, cl, symbols, resolution, bg_mode)
        eds_data.update(amps)

    for elem, matrix in eds_data.items():
        print(f"元素 {elem} ({element_lines[elem]}): shape={matrix.shape}, "
              f"min={matrix.min():.1f}, max={matrix.max():.1f}, mean={matrix.mean():.2f}")
    return eds_data


def _quantify_ezaf(counts_maps, zaf_cfg):
    """
    eZAF 定量修正：把 unmix 计数图换算为逐像素 at.% 图（行和≈100）。

    标定链条（标定块绑定采集仪器、加速电压与参考谱区，见 config 的 spd_zaf）：
    a) counts_sum_i = 全图计数和；
    b) I_std_i = (counts_sum_i / live_time_s) / kratio_i  （等效标准样强度）；
    c) 逐像素 k_i = counts_i(像素) × N_pix / live_time_s / I_std_i
       （全图平均意义下 k_i 回到 kratio_i）；
    d) wt_i = k_i / (Z_i × A_i × F_i)，逐像素归一化为 wt%（和=100）；
    e) wt% → at%（原子量取 exspy.material.elements.<Sym>.General_properties
       .atomic_weight，与 _line_energy_kev 同一数据库，不硬编码）。

    参数：
    - counts_maps: dict，元素列名（如 'NB'）➔ 计数矩阵 (rows_y, cols_x)
    - zaf_cfg: dict，须含 live_time_s（秒）与按元素符号（'Nb' 等）键控的
      kratio / wt / Z / A / F 子表；缺字段时抛 ValueError 并指明缺哪个字段

    返回：(atpct_maps, diag)
    - atpct_maps: dict，元素列名 ➔ at.% 矩阵（float，零计数像素为 NaN）
    - diag: dict，含 I_std、总和谱回验 wt%（counts_sum 走同一链条）及其与
      config 标定 wt 的偏差
    """
    required = ("live_time_s", "kratio", "wt", "Z", "A", "F")
    missing = [k for k in required if k not in (zaf_cfg or {})]
    if missing:
        raise ValueError(
            f"method='unmix_zaf' 的 zaf_cfg 缺少字段: {missing}，"
            f"需要 {list(required)}（见 config 的 samples.<name>.eds.spd_zaf）")

    from exspy.material import elements as elements_db

    live_time = float(zaf_cfg["live_time_s"])
    elems = list(counts_maps.keys())
    symbols = {e: e.title() for e in elems}  # HF->Hf, NB->Nb, TI->Ti, ...
    for e, sym in symbols.items():
        for field in ("kratio", "wt", "Z", "A", "F"):
            if sym not in zaf_cfg[field]:
                raise ValueError(
                    f"method='unmix_zaf' 的 zaf_cfg['{field}'] 缺少元素 '{sym}'"
                    f"（计数图元素列 '{e}'）")

    first = next(iter(counts_maps.values()))
    n_pix = first.size
    # a)+b) 总和谱标定
    counts_sum = {e: float(np.asarray(m, dtype=float).sum())
                  for e, m in counts_maps.items()}
    i_std = {e: (counts_sum[e] / live_time) / float(zaf_cfg["kratio"][symbols[e]])
             for e in elems}

    # c)+d) 逐像素 k 值 ➔ wt%
    wt_maps = {}
    for e in elems:
        sym = symbols[e]
        zaf = (float(zaf_cfg["Z"][sym]) * float(zaf_cfg["A"][sym])
               * float(zaf_cfg["F"][sym]))
        k = np.asarray(counts_maps[e], dtype=float) * n_pix / live_time / i_std[e]
        wt_maps[e] = k / zaf
    with np.errstate(invalid="ignore", divide="ignore"):
        wt_sum = sum(wt_maps.values())
        for e in elems:
            wt_maps[e] = np.where(wt_sum > 0, wt_maps[e] / wt_sum * 100.0, np.nan)

    # e) wt% ➔ at%
    aw = {e: float(getattr(elements_db, symbols[e]).General_properties.atomic_weight)
          for e in elems}
    mol = {e: wt_maps[e] / aw[e] for e in elems}
    mol_sum = sum(mol.values())
    with np.errstate(invalid="ignore", divide="ignore"):
        atpct_maps = {e: np.where(mol_sum > 0, mol[e] / mol_sum * 100.0, np.nan)
                      for e in elems}

    # f) 诊断：总和谱走同一链条回验 wt%，与 config 标定 wt 对比
    wt_check = {}
    for e in elems:
        sym = symbols[e]
        zaf = (float(zaf_cfg["Z"][sym]) * float(zaf_cfg["A"][sym])
               * float(zaf_cfg["F"][sym]))
        k = counts_sum[e] / live_time / i_std[e]  # = kratio_i（定义恒等）
        wt_check[e] = k / zaf
    tot = sum(wt_check.values())
    wt_check = {e: v / tot * 100.0 for e, v in wt_check.items()}
    wt_cfg = {e: float(zaf_cfg["wt"][symbols[e]]) for e in elems}
    diag = {"I_std": i_std, "counts_sum": counts_sum,
            "wt_sum_spectrum": wt_check, "wt_config": wt_cfg,
            "wt_deviation": {e: wt_check[e] - wt_cfg[e] for e in elems}}
    print("eZAF 定量诊断（总和谱回验 wt% vs config 标定 wt%）:")
    for e in elems:
        print(f"  {e} ({symbols[e]}): I_std={i_std[e]:.1f} cps, "
              f"wt% 回验={wt_check[e]:.2f} vs 标定={wt_cfg[e]:.2f} "
              f"(偏差 {wt_check[e] - wt_cfg[e]:+.3f})")
    return atpct_maps, diag


def _apply_orientation(matrix, orientation):
    """
    对元素分布矩阵应用方向校正（transpose / flip_x / flip_y）。

    参数：
    - matrix: 二维 numpy 数组 (rows_y, cols_x)
    - orientation: dict，含 transpose / flip_x / flip_y 布尔标志

    返回：
    - 校正后的二维 numpy 数组
    """
    orientation = orientation or {}
    if orientation.get("transpose", False):
        matrix = matrix.T
    if orientation.get("flip_x", False):
        matrix = matrix[:, ::-1]
    if orientation.get("flip_y", False):
        matrix = matrix[::-1, :]
    return matrix


def load_eds_from_spd(spd_path, element_lines=None, fallback_field_width_mm=None,
                      orientation=None, lazy=False, energy_calib=None,
                      method="roi", resolution_mnka=None, unmix_bg_mode="model",
                      zaf_cfg=None):
    """
    从 EDAX .spd 原始谱图文件加载元素分布图（与 read_eds_folder_simple 输出对齐的组合入口）。

    参数：
    - spd_path: .spd 文件路径
    - element_lines: dict，元素列名 ➔ hyperspy 谱线名；缺省为 Hf-Nb-Ta-Ti-Zr 默认谱线
    - fallback_field_width_mm: 元数据标定缺失时的回退场宽（单位 mm）
    - orientation: dict，方向校正标志 {'transpose', 'flip_x', 'flip_y'}
    - lazy: 是否惰性加载 .spd（默认 False；GB 级大文件建议 True）
    - energy_calib: dict {'offset', 'scale'}（keV），当 .spd 缺失谱元数据时必需；
      元数据齐全的正常文件无需提供
    - method: 提取方法 'roi'（默认，纯窗口积分）/ 'roi_bg'（侧窗背底扣除）/
      'unmix'（背底建模 + 重叠峰簇 NNLS 解混）/
      'unmix_zaf'（unmix + eZAF 定量修正，返回 at.% 图，需 zaf_cfg）
    - resolution_mnka: 探测器能量分辨率（Mn Kα FWHM，eV）。显式提供时优先于
      .spd 元数据：元数据缺失时补设，与元数据不一致时覆盖并打印提示；缺省 None 时保留元数据
    - unmix_bg_mode: unmix 的背底方式 'model'（默认）/ 'presub'
    - zaf_cfg: dict，eZAF 标定块（见 config 的 samples.<name>.eds.spd_zaf），
      仅 method='unmix_zaf' 时使用，缺省 None（既有行为不变）

    返回：
    - element_list: 元素列表
    - eds_data: dict，元素名 ➔ 元素矩阵 (np.array)，形状 (rows_y, cols_x)
    - field_width_mm: 横向 x 方向扫描宽度（单位 mm）
    """
    if element_lines is None:
        element_lines = {"HF": "Hf_La", "NB": "Nb_La", "TA": "Ta_La",
                         "TI": "Ti_Ka", "ZR": "Zr_La"}

    signal = load_spd_signal(spd_path, lazy=lazy, energy_calib=energy_calib,
                             resolution_mnka=resolution_mnka)
    field_width_mm = get_spatial_calib(signal, fallback_field_width_mm)
    eds_data = extract_element_maps(signal, element_lines, method=method,
                                    unmix_bg_mode=unmix_bg_mode, zaf_cfg=zaf_cfg)

    # 应用方向校正，使矩阵方向与 CSV 路径输出一致
    for elem in eds_data:
        eds_data[elem] = _apply_orientation(eds_data[elem], orientation)

    element_list = list(eds_data.keys())
    return element_list, eds_data, field_width_mm


def export_element_csvs(eds_data, out_dir):
    """
    将 eds_data 中每个元素矩阵导出为与 EDAX 软件 CSV 导出相同的格式。

    文件格式与 data/EDS/<sample>/<ELEM>.csv 一致：
    - 前 3 行为元数据行（Path/Date、Matrix/KV/WD/FieldWidth/Mag、Dwell/Datatype/SMax/Frames）
    - 空行后以 'X/Y' 标志行开始，行列出列标签 1..rows_y
    - 数据区为转置回 (cols_x, rows_y) 方向的矩阵，首列为行索引 1..cols_x，末列为空列
    可直接被 EDS_processing.read_single_eds_csv_simple 读取，用于缓存与新旧路径交叉比对。

    参数：
    - eds_data: dict，元素名 ➔ 元素矩阵 (np.array)，形状 (rows_y, cols_x)
    - out_dir: 输出目录（不存在时自动创建）
    """
    os.makedirs(out_dir, exist_ok=True)

    for elem, matrix in eds_data.items():
        rows_y, cols_x = matrix.shape
        # 转置回 EDAX CSV 的存储方向：数据行为 cols_x，数据列为 rows_y
        out_matrix = matrix.T

        out_path = os.path.join(out_dir, f"{elem}.csv")
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write("Path     :, (exported from .spd by EDS_raw_processing.py),\t\t,"
                    "Date     :, ,\t\t\n")
            f.write(f"Matrix:     :, {cols_x} x {rows_y}, ,KV     :, , ,WD(mm)    :, , "
                    f",FieldWidth    :, , ,Mag    :, ,\t\t\n")
            f.write(f"Dwell(us)    :, , ,Datatype    :, {elem}_Roi, ,SMax    :, , "
                    f",Frames    :, ,\t\t\n")
            f.write("\n")
            # X/Y 标志行：列标签 1..rows_y，末列为空
            f.write("X/Y    , " + ",".join(str(i) for i in range(1, rows_y + 1)) + ",\n")
            # 数据行：行索引 + 数值 + 末尾空列
            for row_idx, row in enumerate(out_matrix, start=1):
                values = ",".join(str(int(v)) if float(v).is_integer() else f"{v:.6g}"
                                  for v in row)
                f.write(f"{row_idx},{values},\n")
        print(f"已导出 {out_path} ({cols_x} 行 x {rows_y} 列)")


def _parse_line_args(line_args):
    """解析 --lines 参数（ELEM=Line 形式）为 element_lines 字典。"""
    element_lines = {}
    for item in line_args:
        if "=" not in item:
            raise ValueError(f"--lines 参数格式应为 ELEM=Line（如 HF=Hf_La），收到: {item}")
        elem, line = item.split("=", 1)
        element_lines[elem.strip().upper()] = line.strip()
    return element_lines


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="从 EDAX .spd 原始谱图提取元素分布图（调试用）。\n"
                    "示例: python EDS_raw_processing.py --spd ../data/EDS/test_raw/test.spd "
                    "--sample test --export-csv --out-dir ../tmp/spd_debug\n"
                    "unmix_zaf 示例: python EDS_raw_processing.py "
                    "--spd ../data/EDS/UFH1_raw/UFH1.spd --sample UFH1 --lazy "
                    "--method unmix_zaf --energy-offset 0 --energy-scale 0.005 "
                    "--export-csv --out-dir ../tmp/spd_zaf_debug\n"
                    "（unmix_zaf 的 spd_zaf 标定块自动从 --sample 配置读取，"
                    "标定绑定采集仪器与加速电压，缺 spd_zaf 配置时会报 ValueError）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--spd", required=True,
                        help=".spd 文件路径（必需），如 ../data/EDS/test_raw/test.spd")
    parser.add_argument("--sample", default=None,
                        help="样品名（默认 None）。提供时从 configs/config.json 读取 "
                             "element_lines / spd_orientation / field_width_mm 配置")
    parser.add_argument("--lines", nargs="*", default=None,
                        help="元素谱线映射，格式 ELEM=Line（如 HF=Hf_La NB=Nb_La）。"
                             "缺省时优先用 --sample 配置，否则用 Hf-Nb-Ta-Ti-Zr 默认谱线")
    parser.add_argument("--fallback-field-width", type=float, default=None,
                        help="元数据标定缺失时的回退扫描场宽（单位 mm，默认 None；"
                             "--sample 提供时缺省取该样品的 field_width_mm）")
    parser.add_argument("--transpose", action="store_true",
                        help="对输出矩阵做转置（方向校正，默认关闭）")
    parser.add_argument("--flip-x", action="store_true",
                        help="对输出矩阵做 x 方向翻转（方向校正，默认关闭）")
    parser.add_argument("--flip-y", action="store_true",
                        help="对输出矩阵做 y 方向翻转（方向校正，默认关闭）")
    parser.add_argument("--export-csv", action="store_true",
                        help="将元素分布图导出为 EDAX CSV 格式（默认不导出）")
    parser.add_argument("--lazy", action="store_true",
                        help="惰性加载 .spd（dask 分块计算，GB 级大文件建议开启，默认关闭）")
    parser.add_argument("--method", choices=["roi", "roi_bg", "unmix", "unmix_zaf"],
                        default=None,
                        help="元素图提取方法：roi=纯窗口积分（默认）；roi_bg=侧窗背底扣除"
                             "（低剂量 ~14 计数/像素下会产生负像素、破坏 at.% 归一化，"
                             "不推荐定量使用）；unmix=背底建模+重叠峰簇 NNLS 解混；"
                             "unmix_zaf=unmix+eZAF 定量修正（返回 at.% 图，"
                             "标定块从 --sample 的 spd_zaf 配置读取）。"
                             "--sample 提供时缺省取 config 的 spd_extraction_method")
    parser.add_argument("--resolution-mnka", type=float, default=None,
                        help="探测器能量分辨率（Mn Kα FWHM，单位 eV，默认 None；"
                             "显式提供时优先于 .spd 元数据（不一致时覆盖并打印提示），"
                             "缺省时保留元数据；--sample 时缺省取 config 的 spd_resolution_mnka）")
    parser.add_argument("--unmix-bg", choices=["model", "presub"], default="model",
                        help="unmix 背底方式：model=设计矩阵内置常数+斜率列（默认）；"
                             "presub=侧窗线性插值预扣")
    parser.add_argument("--energy-offset", type=float, default=None,
                        help="能量轴原点（单位 keV）。仅在 .spd 缺失谱元数据时生效；"
                             "需与 --energy-scale 同时提供（默认 None）")
    parser.add_argument("--energy-scale", type=float, default=None,
                        help="能量轴通道宽度（单位 keV/通道，如 5 eV/通道填 0.005）。"
                             "仅在 .spd 缺失谱元数据时生效；需与 --energy-offset 同时提供（默认 None）")
    parser.add_argument("--out-dir", default="../tmp/spd_debug",
                        help="CSV 导出目录（默认 ../tmp/spd_debug）")
    args = parser.parse_args()

    element_lines = None
    orientation = None
    fallback_fw = args.fallback_field_width
    method = args.method
    resolution_mnka = args.resolution_mnka
    zaf_cfg = None

    # 提供样品名时从配置文件读取 EDS source 配置作为缺省
    if args.sample:
        from config_loader import get_eds_source_config, get_alignment_config
        src_cfg = get_eds_source_config(args.sample)
        element_lines = src_cfg["element_lines"]
        orientation = src_cfg["spd_orientation"]
        zaf_cfg = src_cfg.get("spd_zaf")
        if fallback_fw is None:
            fallback_fw = get_alignment_config("eds", args.sample)["field_width_mm"]
        if method is None:
            method = src_cfg["spd_extraction_method"]
        if resolution_mnka is None:
            resolution_mnka = src_cfg["spd_resolution_mnka"]

    # 命令行显式参数优先于配置
    if args.lines:
        element_lines = _parse_line_args(args.lines)
    if args.transpose or args.flip_x or args.flip_y:
        orientation = {"transpose": args.transpose,
                       "flip_x": args.flip_x, "flip_y": args.flip_y}
    energy_calib = None
    if args.energy_offset is not None or args.energy_scale is not None:
        if args.energy_offset is None or args.energy_scale is None:
            parser.error("--energy-offset 与 --energy-scale 必须同时提供")
        energy_calib = {"offset": args.energy_offset, "scale": args.energy_scale}

    element_list, eds_data, field_width_mm = load_eds_from_spd(
        spd_path=args.spd,
        element_lines=element_lines,
        fallback_field_width_mm=fallback_fw,
        orientation=orientation,
        lazy=args.lazy,
        energy_calib=energy_calib,
        method=method or "roi",
        resolution_mnka=resolution_mnka,
        unmix_bg_mode=args.unmix_bg,
        zaf_cfg=zaf_cfg,
    )

    print(f"\n共提取 {len(element_list)} 个元素: {element_list}")
    for elem, matrix in eds_data.items():
        print(f"  {elem}: shape={matrix.shape}, dtype={matrix.dtype}, "
              f"total={matrix.sum():.0f}")
    print(f"field_width_mm = {field_width_mm}")

    if args.export_csv:
        export_element_csvs(eds_data, args.out_dir)

    sys.exit(0)

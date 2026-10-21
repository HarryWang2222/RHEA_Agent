"""RHEA 可视化查询 GUI 的入口模块。

提供基于 PyQt6 的主窗口 `MainWindow`，整合样本选择、散点绘图、
热图叠加、交互选点、多选统计及视图控制等功能。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from codes_for_rhea.gui.canvas_widget import CanvasWidget
from codes_for_rhea.gui.config import (
    DB_DIR,
    DEFAULT_CMAPS,
    DEFAULT_COLOR_FIELD,
    DEFAULT_HEATMAP_ALPHA,
    ELEMENTS,
    GRID_RESOLUTION,
    INTERPOLATION_METHODS,
)
from codes_for_rhea.gui.data_loader import (
    get_numeric_columns,
    get_point_detail,
    load_eds_original_for_heatmap,
    load_ebsd_ipf_image,
    load_sample_data,
)
from codes_for_rhea.gui.detail_panel import DetailPanel
from codes_for_rhea.gui.heatmap_layer import generate_heatmap_data
from codes_for_rhea.gui.sample_selector import SampleSelector


class MainWindow(QMainWindow):
    """主应用窗口，负责整体 UI 布局与业务逻辑调度。

    界面采用左右分栏（QSplitter）：
    - 左侧：Matplotlib 画布（CanvasWidget），展示散点图与热图叠加。
    - 右侧：控制面板，包括样本选择、热图控制、视图控制及详情面板。
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RHEA 可视化查询 GUI")
        self.setGeometry(100, 100, 1400, 900)

        # 当前加载的数据状态
        self._current_df: pd.DataFrame | None = None
        self._current_sample: str = ""
        self._cached_grid_z: np.ndarray | None = None
        self._cached_extent: tuple[float, float, float, float] | None = None
        self._ipf_image: np.ndarray | None = None
        self._ipf_extent: tuple[float, float, float, float] | None = None
        self._has_ebsd: bool = False

        # 中央水平分割器：左侧画布 + 右侧控制面板
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # ---- 左侧：Matplotlib 画布 ----
        self._canvas = CanvasWidget()
        # 信号槽连接：单点选中、多点框选
        self._canvas.point_selected.connect(self._on_point_selected)
        self._canvas.points_selected.connect(self._on_points_selected)
        splitter.addWidget(self._canvas)

        # ---- 右侧：控制面板 ----
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setContentsMargins(8, 8, 8, 8)
        splitter.addWidget(control_panel)
        splitter.setSizes([980, 420])

        # 样本选择器
        self._sample_selector = SampleSelector(DB_DIR)
        self._sample_selector.load_requested.connect(self._load_sample)
        control_layout.addWidget(self._sample_selector)

        # 热图控制区域
        heatmap_box = QVBoxLayout()
        heatmap_box.addWidget(QLabel("<b>热图控制</b>"))

        # 散点颜色字段选择
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("散点颜色:"))
        self._color_field_combo = QComboBox()
        self._color_field_combo.currentTextChanged.connect(
            self._on_color_field_changed
        )
        row1.addWidget(self._color_field_combo, stretch=1)
        heatmap_box.addLayout(row1)

        # 热图元素选择（EDS 元素）
        row1b = QHBoxLayout()
        row1b.addWidget(QLabel("热图元素:"))
        self._heatmap_element_combo = QComboBox()
        self._heatmap_element_combo.addItems(ELEMENTS)
        row1b.addWidget(self._heatmap_element_combo, stretch=1)
        heatmap_box.addLayout(row1b)

        # 颜色映射（colormap）选择
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("颜色映射:"))
        self._cmap_combo = QComboBox()
        self._cmap_combo.addItems(DEFAULT_CMAPS)
        self._cmap_combo.setCurrentText("viridis")
        row2.addWidget(self._cmap_combo, stretch=1)
        heatmap_box.addLayout(row2)

        # 热图透明度滑块
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("透明度:"))
        self._alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self._alpha_slider.setRange(0, 100)
        self._alpha_slider.setValue(int(DEFAULT_HEATMAP_ALPHA * 100))
        self._alpha_label = QLabel(f"{DEFAULT_HEATMAP_ALPHA:.2f}")
        self._alpha_slider.valueChanged.connect(self._on_alpha_changed)
        row3.addWidget(self._alpha_slider, stretch=1)
        row3.addWidget(self._alpha_label)
        heatmap_box.addLayout(row3)

        # 插值方法选择
        row4 = QHBoxLayout()
        row4.addWidget(QLabel("插值:"))
        self._interp_combo = QComboBox()
        self._interp_combo.addItems(INTERPOLATION_METHODS)
        row4.addWidget(self._interp_combo, stretch=1)
        heatmap_box.addLayout(row4)

        # 生成 / 清除热图按钮
        self._heatmap_btn = QPushButton("生成热图")
        self._heatmap_btn.clicked.connect(self._generate_heatmap)
        heatmap_box.addWidget(self._heatmap_btn)

        self._clear_heatmap_btn = QPushButton("清除热图")
        self._clear_heatmap_btn.clicked.connect(self._canvas.clear_heatmap)
        heatmap_box.addWidget(self._clear_heatmap_btn)

        control_layout.addLayout(heatmap_box)

        # 视图控制区域
        view_box = QVBoxLayout()
        view_box.addWidget(QLabel("<b>视图控制</b>"))

        self._reset_btn = QPushButton("重置视图")
        self._reset_btn.clicked.connect(self._canvas.reset_view)
        view_box.addWidget(self._reset_btn)

        self._grid_chk = QCheckBox("显示网格")
        self._grid_chk.setChecked(True)
        self._grid_chk.toggled.connect(self._canvas.toggle_grid)
        view_box.addWidget(self._grid_chk)

        self._scatter_chk = QCheckBox("显示散点")
        self._scatter_chk.setChecked(True)
        self._scatter_chk.toggled.connect(self._canvas.toggle_scatter)
        view_box.addWidget(self._scatter_chk)

        self._ipf_chk = QCheckBox("显示IPF")
        self._ipf_chk.setChecked(False)
        self._ipf_chk.setEnabled(False)
        self._ipf_chk.toggled.connect(self._canvas.toggle_ipf)
        view_box.addWidget(self._ipf_chk)

        control_layout.addLayout(view_box)
        control_layout.addStretch(1)

        # 详情面板（单点信息 / 多选统计）
        self._detail = DetailPanel()
        control_layout.addWidget(self._detail)

        # 状态栏
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._update_status()

        # 菜单栏
        self._build_menu()

        # 自动加载第一个样本（如果存在）
        first = self._sample_selector.current_sample()
        if first:
            self._load_sample(first)

    # ------------------------------------------------------------------ 菜单栏
    def _build_menu(self) -> None:
        """构建顶部菜单栏：文件、视图、帮助。"""
        menubar = self.menuBar()

        file_menu = menubar.addMenu("文件")
        exit_act = QAction("退出", self)
        exit_act.setShortcut("Ctrl+Q")
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

        view_menu = menubar.addMenu("视图")
        reset_act = QAction("重置视图", self)
        reset_act.triggered.connect(self._canvas.reset_view)
        view_menu.addAction(reset_act)

        grid_act = QAction("网格", self)
        grid_act.setCheckable(True)
        grid_act.setChecked(True)
        grid_act.toggled.connect(self._grid_chk.setChecked)
        self._grid_chk.toggled.connect(grid_act.setChecked)
        view_menu.addAction(grid_act)

        scatter_act = QAction("散点", self)
        scatter_act.setCheckable(True)
        scatter_act.setChecked(True)
        scatter_act.toggled.connect(self._scatter_chk.setChecked)
        self._scatter_chk.toggled.connect(scatter_act.setChecked)
        view_menu.addAction(scatter_act)

        self._ipf_act = QAction("EBSD IPF", self)
        self._ipf_act.setCheckable(True)
        self._ipf_act.setEnabled(False)
        self._ipf_act.toggled.connect(self._ipf_chk.setChecked)
        self._ipf_chk.toggled.connect(self._ipf_act.setChecked)
        view_menu.addAction(self._ipf_act)

        help_menu = menubar.addMenu("帮助")
        about_act = QAction("关于", self)
        about_act.triggered.connect(
            lambda: self._status.showMessage(
                "RHEA Visual Query GUI — PyQt6 + Matplotlib", 5000
            )
        )
        help_menu.addAction(about_act)

    # ------------------------------------------------------------------ 数据加载
    def _load_sample(self, sample_name: str) -> None:
        """加载指定样本的数据并更新 UI。

        Parameters
        ----------
        sample_name:
            数据库文件名（不含 `.db` 后缀）。
        """
        if not sample_name:
            return

        self._status.showMessage(f"Loading {sample_name} ...")
        QApplication.processEvents()

        try:
            df = load_sample_data(sample_name, DB_DIR)
        except Exception as exc:
            self._status.showMessage(f"Error loading {sample_name}: {exc}", 5000)
            return

        self._current_df = df
        self._current_sample = sample_name
        self._detail.set_sample_name(sample_name)

        # 更新散点颜色字段下拉框：列出所有数值列
        numeric_cols = get_numeric_columns(df, exclude=["RelX", "RelY"])
        current_color = self._color_field_combo.currentText()
        self._color_field_combo.blockSignals(True)
        self._color_field_combo.clear()
        self._color_field_combo.addItems(numeric_cols)
        if current_color in numeric_cols:
            self._color_field_combo.setCurrentText(current_color)
        elif DEFAULT_COLOR_FIELD in numeric_cols:
            self._color_field_combo.setCurrentText(DEFAULT_COLOR_FIELD)
        self._color_field_combo.blockSignals(False)

        # 恢复热图元素选择（如果该元素仍有效）
        current_heat = self._heatmap_element_combo.currentText()
        self._heatmap_element_combo.blockSignals(True)
        self._heatmap_element_combo.clear()
        self._heatmap_element_combo.addItems(ELEMENTS)
        if current_heat in ELEMENTS:
            self._heatmap_element_combo.setCurrentText(current_heat)
        self._heatmap_element_combo.blockSignals(False)

        # 将数据推送至画布进行绘制
        field = self._color_field_combo.currentText() or DEFAULT_COLOR_FIELD
        self._canvas.set_data(df, color_field=field)
        self._detail.clear()

        # 自动尝试加载 EBSD IPF 数据
        self._canvas.clear_ipf()
        self._ipf_image = None
        self._ipf_extent = None
        self._has_ebsd = False

        try:
            ipf_result = load_ebsd_ipf_image(sample_name, DB_DIR)
        except Exception:
            ipf_result = None

        if ipf_result is not None:
            self._ipf_image, self._ipf_extent = ipf_result
            self._has_ebsd = True
            self._canvas.set_ipf_image(self._ipf_image, self._ipf_extent)
            self._ipf_chk.setChecked(True)
            self._ipf_chk.setEnabled(True)
            self._ipf_act.setEnabled(True)
            self._ipf_act.setChecked(True)
        else:
            self._ipf_chk.setChecked(False)
            self._ipf_chk.setEnabled(False)
            self._ipf_act.setEnabled(False)
            self._ipf_act.setChecked(False)

        self._update_status()

    # ------------------------------------------------------------------ 热图
    def _generate_heatmap(self) -> None:
        """根据当前选中的 EDS 元素生成插值热图并叠加到画布上。"""
        if self._current_df is None or self._current_df.empty:
            self._status.showMessage("No data loaded", 3000)
            return

        element = self._heatmap_element_combo.currentText()
        if not element:
            self._status.showMessage("No heat-map element selected", 3000)
            return

        # 1. 加载 EDS 原始像素级数据
        try:
            df_eds = load_eds_original_for_heatmap(
                self._current_sample, element, DB_DIR
            )
        except Exception as exc:
            self._status.showMessage(f"EDS load error: {exc}", 5000)
            return

        df_eds = df_eds.dropna(subset=["RelX", "RelY", "value"])
        if df_eds.empty:
            self._status.showMessage("No valid EDS points for heat-map", 3000)
            return

        # 2. 插值生成热图网格数据
        try:
            grid_x, grid_y, grid_z, actual_method = generate_heatmap_data(
                df_eds["RelX"].values,
                df_eds["RelY"].values,
                df_eds["value"].values,
                resolution=GRID_RESOLUTION,
                method=self._interp_combo.currentText(),
            )
        except Exception as exc:
            self._status.showMessage(f"Heat-map error: {exc}", 5000)
            return

        # 3. 将热图推送到画布显示
        extent = (
            float(grid_x.min()),
            float(grid_x.max()),
            float(grid_y.min()),
            float(grid_y.max()),
        )
        alpha = self._alpha_slider.value() / 100.0
        self._canvas.set_heatmap(grid_z, extent, self._cmap_combo.currentText(), alpha)
        self._cached_grid_z = grid_z
        self._cached_extent = extent
        if actual_method != self._interp_combo.currentText():
            self._status.showMessage(
                f"热图已生成（数据量过大，自动降级为 {actual_method} 插值）", 5000
            )
        else:
            self._status.showMessage(f"热图已生成: {element}", 3000)

    def _on_color_field_changed(self, field: str) -> None:
        """散点颜色字段变更回调：更新画布颜色映射。"""
        if self._current_df is not None and field in self._current_df.columns:
            self._canvas.set_color_field(field)

    def _on_alpha_changed(self, value: int) -> None:
        """透明度滑块变更回调：实时更新热图透明度。"""
        alpha = value / 100.0
        self._alpha_label.setText(f"{alpha:.2f}")
        self._canvas.update_heatmap_alpha(alpha)

    # ------------------------------------------------------------------ 选点交互
    def _on_point_selected(self, sample_id: int) -> None:
        """画布单点选中回调：在详情面板展示该点完整信息。

        Parameters
        ----------
        sample_id:
            选中点的 sample_id。
        """
        try:
            data = get_point_detail(self._current_sample, sample_id, DB_DIR)
        except Exception as exc:
            self._status.showMessage(f"Detail error: {exc}", 3000)
            return
        self._detail.show_single(data)
        self._update_status()

    def _on_points_selected(self, sample_ids: list[int]) -> None:
        """画布多点框选回调：在详情面板展示统计汇总。

        Parameters
        ----------
        sample_ids:
            框选范围内的所有 sample_id 列表。
        """
        if self._current_df is None:
            return
        sub = self._current_df[self._current_df["sample_id"].isin(sample_ids)]
        if sub.empty:
            return
        self._detail.show_multiple(sub)
        self._update_status()

    # ------------------------------------------------------------------ 状态栏
    def _update_status(self) -> None:
        """更新状态栏信息：当前样本、总位点数、选中位点数。"""
        total = len(self._current_df) if self._current_df is not None else 0
        sel = len(self._canvas.get_selected_sample_ids())
        ebsd_mark = " | EBSD: ✓" if self._has_ebsd else ""
        self._status.showMessage(
            f"样本: {self._current_sample or '—'}  |  "
            f"总位点: {total}  |  "
            f"选中: {sel}{ebsd_mark}"
        )


def main() -> int:
    """GUI 程序入口：创建 QApplication 并启动主窗口。

    Returns
    -------
    int
        进程退出码。
    """
    app = QApplication(sys.argv)
    app.setApplicationName("RHEA_GUI")
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

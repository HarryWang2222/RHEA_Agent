"""基于 Matplotlib 的画布组件，用于 RelX × RelY 散点图与热图叠加可视化。

底层使用 `FigureCanvasQTAgg` 嵌入 PyQt6，支持鼠标悬停提示、单点点击选中、
Ctrl + 左键框选多、右键平移、滚轮缩放等交互。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication, QSizePolicy, QWidget

from codes_for_rhea.gui.config import DEFAULT_COLOR_FIELD


class CanvasWidget(FigureCanvas):
    """RHEA 样本可视化交互式 Matplotlib 画布。

    图层堆叠顺序（自下而上）：
        1. 热图图像（可选）
        2. 50 µm 间隔网格线
        3. 按当前字段着色的散点
        4. 选中高亮 + 悬浮标注

    Signals
    -------
    point_selected(int):
        用户单击选中单个点时发出，携带该点的 sample_id。
    points_selected(list):
        用户框选多个点时发出，携带 sample_id 列表。
    """

    point_selected = pyqtSignal(int)
    points_selected = pyqtSignal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        # 初始化 Matplotlib Figure 与 Axes
        self._fig = Figure(figsize=(8, 8), tight_layout=True)
        super().__init__(self._fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._ax = self._fig.add_subplot(111)
        self._ax.set_aspect("equal", adjustable="box")
        self._ax.set_xlabel("RelX (µm)")
        self._ax.set_ylabel("RelY (µm)")

        # 数据状态
        self._df: pd.DataFrame | None = None
        self._color_field = DEFAULT_COLOR_FIELD
        self._selected_ids: set[int] = set()

        # 图形元素（Artists）
        self._heatmap_img = None
        self._scatter = None
        self._hover_annot = None
        self._grid_on = True
        self._scatter_on = True
        self._rect_patch = None
        self._rect_start = None
        self._cbar = None
        self._ipf_img = None

        # 交互状态
        self._pan_start = None
        self._base_xlim = None
        self._base_ylim = None

        # 绑定 Matplotlib 鼠标事件
        self.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.mpl_connect("button_press_event", self._on_mouse_press)
        self.mpl_connect("button_release_event", self._on_mouse_release)
        self.mpl_connect("scroll_event", self._on_scroll)

        # 初始空绘制
        self.draw_idle()

    # ------------------------------------------------------------------ 公共接口
    def set_data(self, df: pd.DataFrame, color_field: str | None = None) -> None:
        """替换当前展示的数据集并重绘散点。

        Parameters
        ----------
        df:
            包含至少 ``sample_id``、``RelX``、``RelY`` 及着色所需列的 DataFrame。
        color_field:
            散点默认着色字段。若为 ``None``，则保留之前的字段。
        """
        self._df = df.copy()
        self._selected_ids.clear()
        if color_field is not None:
            self._color_field = color_field

        # 移除旧的颜色条（colorbar）
        if self._cbar is not None:
            self._cbar.remove()
            self._cbar = None

        self._reset_axes()
        self._draw_scatter()
        self._draw_selection()
        self.draw_idle()
        # 记录初始视图范围，用于重置
        self._base_xlim = self._ax.get_xlim()
        self._base_ylim = self._ax.get_ylim()

    def update_heatmap_alpha(self, alpha: float) -> None:
        """实时更新热图透明度。

        Parameters
        ----------
        alpha:
            透明度值，范围 ``[0, 1]``。
        """
        if self._heatmap_img is not None:
            self._heatmap_img.set_alpha(alpha)
            self.draw_idle()

    def set_heatmap(
        self,
        data: np.ndarray,
        extent: tuple[float, float, float, float],
        cmap: str,
        alpha: float,
    ) -> None:
        """在画布上叠加插值热图。

        Parameters
        ----------
        data:
            二维数组，已在 convex hull 外填充 NaN。
        extent:
            数据坐标系下的边界 ``(left, right, bottom, top)``。
        cmap:
            Matplotlib 颜色映射名称。
        alpha:
            不透明度 ``[0, 1]``。
        """
        self.clear_heatmap()
        # 复制 colormap 并设置无效值（NaN）的显示样式
        cmap_obj = matplotlib.colormaps.get_cmap(cmap).copy()
        cmap_obj.set_bad(color='grey', alpha=0.3)
        self._heatmap_img = self._ax.imshow(
            data,
            origin="lower",
            extent=extent,
            cmap=cmap_obj,
            alpha=alpha,
            aspect="equal",
            interpolation="bilinear",
            zorder=0,
        )
        self.draw_idle()

    def clear_heatmap(self) -> None:
        """若存在热图图层，则将其移除。"""
        if self._heatmap_img is not None:
            self._heatmap_img.remove()
            self._heatmap_img = None
            self.draw_idle()

    def reset_view(self) -> None:
        """恢复初始数据视图范围。"""
        if self._base_xlim is not None and self._base_ylim is not None:
            self._ax.set_xlim(self._base_xlim)
            self._ax.set_ylim(self._base_ylim)
            self.draw_idle()

    def toggle_grid(self, enabled: bool) -> None:
        """显示或隐藏 50 µm 网格线。

        Parameters
        ----------
        enabled:
            True 为显示，False 为隐藏。
        """
        self._grid_on = enabled
        self._draw_grid()
        self.draw_idle()

    def toggle_scatter(self, enabled: bool) -> None:
        """显示或隐藏散点。

        Parameters
        ----------
        enabled:
            True 为显示，False 为隐藏。
        """
        self._scatter_on = enabled
        if self._scatter is not None:
            self._scatter.set_visible(enabled)
        self.draw_idle()

    def set_ipf_image(self, rgb_image: np.ndarray, extent: tuple[float, float, float, float]) -> None:
        """在画布上叠加 EBSD IPF 反极图底图。

        Parameters
        ----------
        rgb_image: np.ndarray, shape (rows, cols, 3)
            RGB 图像数组，值域 [0, 1]。
        extent: tuple
            (left, right, bottom, top) 数据坐标边界。
        """
        self.clear_ipf()
        self._ipf_img = self._ax.imshow(
            rgb_image,
            origin="lower",
            extent=extent,
            aspect="equal",
            interpolation="nearest",
            zorder=-1,
        )
        self.draw_idle()

    def clear_ipf(self) -> None:
        """若存在 IPF 图层，则将其移除。"""
        if self._ipf_img is not None:
            self._ipf_img.remove()
            self._ipf_img = None
            self.draw_idle()

    def toggle_ipf(self, enabled: bool) -> None:
        """显示或隐藏 IPF 底图。"""
        if self._ipf_img is not None:
            self._ipf_img.set_visible(enabled)
            self.draw_idle()

    def toggle_labels(self, enabled: bool) -> None:
        """标签功能已不再使用，保留此方法以兼容旧接口。"""
        pass

    def get_selected_sample_ids(self) -> list[int]:
        """返回当前已选中的 sample_id 列表（升序）。"""
        return sorted(self._selected_ids)

    def set_color_field(self, field: str) -> None:
        """更换散点着色所用的标量字段并重绘。

        Parameters
        ----------
        field:
            DataFrame 中的列名。
        """
        self._color_field = field
        self._draw_scatter()
        self._draw_selection()
        self.draw_idle()

    # ------------------------------------------------------------------ 绘制方法
    def _reset_axes(self) -> None:
        """清空 Axes 并重置为初始状态（保留网格设置）。"""
        self._ax.clear()
        self._ax.set_aspect("equal", adjustable="box")
        self._ax.set_xlabel("RelX (µm)")
        self._ax.set_ylabel("RelY (µm)")
        self._heatmap_img = None
        self._scatter = None
        self._hover_annot = None
        self._rect_patch = None
        self._ipf_img = None
        self._draw_grid()

    def _draw_grid(self) -> None:
        """根据 _grid_on 状态绘制网格线。"""
        if not self._grid_on:
            return
        self._ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)

    def _draw_scatter(self) -> None:
        """根据当前数据与颜色字段绘制散点。"""
        if self._df is None or self._df.empty:
            return

        x = self._df["RelX"].values
        y = self._df["RelY"].values
        c = (
            self._df[self._color_field].values
            if self._color_field in self._df.columns
            else np.ones(len(self._df))
        )

        # 移除旧散点
        if self._scatter is not None:
            self._scatter.remove()

        self._scatter = self._ax.scatter(
            x, y, c=c, cmap="viridis", s=40, edgecolors="k", linewidths=0.3, zorder=2
        )
        self._scatter.set_visible(self._scatter_on)

    def _draw_selection(self) -> None:
        """根据 _selected_ids 更新散点的大小、边缘颜色与线宽以高亮选中项。"""
        if self._scatter is None or self._df is None:
            self.draw_idle()
            return

        mask = self._df["sample_id"].isin(self._selected_ids).values
        sizes = np.where(mask, 100, 40)
        edgecolors = np.full(len(self._df), "k", dtype=object)
        edgecolors[mask] = "red"
        lw = np.where(mask, 2.0, 0.3)

        self._scatter.set_sizes(sizes)
        self._scatter.set_edgecolors(edgecolors.tolist())
        self._scatter.set_linewidths(lw)
        self.draw_idle()

    # ------------------------------------------------------------------ 事件处理
    def _on_mouse_move(self, event) -> None:
        """鼠标移动事件：处理悬浮提示、框选矩形拖拽、右键平移。"""
        if event.inaxes != self._ax:
            self._clear_hover()
            return

        # 悬浮提示：查找距离鼠标最近的点
        if self._df is not None:
            x, y = event.xdata, event.ydata
            dists = (
                (self._df["RelX"] - x) ** 2 + (self._df["RelY"] - y) ** 2
            ) ** 0.5
            nearest = dists.idxmin()
            min_dist = dists.iloc[nearest]
            if min_dist < 15:  # µm 容差
                row = self._df.iloc[nearest]
                text = (
                    f"ID: {int(row['sample_id'])}\n"
                    f"({row['RelX']:.1f}, {row['RelY']:.1f})"
                )
                if all(k in row for k in ("H", "M", "L")):
                    text += f"\nH:{row['H']:.2f} M:{row['M']:.2f} L:{row['L']:.2f}"
                self._show_hover(
                    row["RelX"], row["RelY"], text
                )
            else:
                self._clear_hover()

        # 左键拖拽更新框选矩形
        if self._rect_start is not None and event.button == 1:
            self._update_rect(event.xdata, event.ydata)

        # 右键拖拽执行平移
        if self._pan_start is not None and event.button == 3:
            self._do_pan(event.xdata, event.ydata)

    def _on_mouse_press(self, event) -> None:
        """鼠标按下事件：左键单点选中 / Ctrl + 左键框选，右键开始平移。"""
        if event.inaxes != self._ax or self._df is None:
            return

        if event.button == 1:  # 左键
            # 若按住 Ctrl，启动矩形框选
            modifiers = QApplication.keyboardModifiers()
            if modifiers == Qt.KeyboardModifier.ControlModifier:
                self._rect_start = (event.xdata, event.ydata)
            else:
                # 单击：查找最近点并选中
                x, y = event.xdata, event.ydata
                dists = (
                    (self._df["RelX"] - x) ** 2 + (self._df["RelY"] - y) ** 2
                ) ** 0.5
                nearest = dists.idxmin()
                if dists.iloc[nearest] < 15:
                    sid = int(self._df.iloc[nearest]["sample_id"])
                    self._selected_ids = {sid}
                    self._draw_selection()
                    self.draw_idle()
                    self.point_selected.emit(sid)

        elif event.button == 3:  # 右键
            # 记录平移起始位置与当前坐标轴范围
            self._pan_start = (event.xdata, event.ydata)
            self._pan_xlim = self._ax.get_xlim()
            self._pan_ylim = self._ax.get_ylim()

    def _on_mouse_release(self, event) -> None:
        """鼠标释放事件：结束框选或平移。"""
        if event.inaxes != self._ax:
            return

        if event.button == 1 and self._rect_start is not None:
            self._finish_rect(event.xdata, event.ydata)

        if event.button == 3 and self._pan_start is not None:
            self._pan_start = None

    def _on_scroll(self, event) -> None:
        """滚轮事件：以鼠标位置为中心缩放视图。"""
        if event.inaxes != self._ax:
            return
        base_scale = 1.2
        scale = 1.0 / base_scale if event.button == "up" else base_scale

        xlim = self._ax.get_xlim()
        ylim = self._ax.get_ylim()

        xdata = event.xdata
        ydata = event.ydata

        # 以鼠标位置为中心计算新的坐标轴范围
        new_xlim = [
            xdata - (xdata - xlim[0]) * scale,
            xdata + (xlim[1] - xdata) * scale,
        ]
        new_ylim = [
            ydata - (ydata - ylim[0]) * scale,
            ydata + (ylim[1] - ydata) * scale,
        ]

        self._ax.set_xlim(new_xlim)
        self._ax.set_ylim(new_ylim)
        self.draw_idle()

    # ------------------------------------------------------------------ 辅助方法
    def _show_hover(self, x: float, y: float, text: str) -> None:
        """在指定坐标显示悬浮标注框。"""
        if self._hover_annot is not None:
            self._hover_annot.remove()
        self._hover_annot = self._ax.annotate(
            text,
            xy=(x, y),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.8),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
            fontsize=8,
            zorder=5,
        )
        self.draw_idle()

    def _clear_hover(self) -> None:
        """清除悬浮标注框。"""
        if self._hover_annot is not None:
            self._hover_annot.remove()
            self._hover_annot = None
            self.draw_idle()

    def _update_rect(self, x1: float, y1: float) -> None:
        """更新框选矩形的大小与位置（拖拽过程中）。"""
        if self._rect_patch is not None:
            self._rect_patch.remove()
        x0, y0 = self._rect_start
        self._rect_patch = Rectangle(
            (min(x0, x1), min(y0, y1)),
            abs(x1 - x0),
            abs(y1 - y0),
            linewidth=1,
            edgecolor="red",
            facecolor="none",
            linestyle="--",
            zorder=6,
        )
        self._ax.add_patch(self._rect_patch)
        self.draw_idle()

    def _finish_rect(self, x1: float | None, y1: float | None) -> None:
        """完成框选：移除矩形、计算范围内点并发出选中信号。

        Parameters
        ----------
        x1, y1:
            矩形对角点坐标。若任一为空则取消框选。
        """
        if self._rect_patch is not None:
            self._rect_patch.remove()
            self._rect_patch = None
        x0, y0 = self._rect_start
        self._rect_start = None

        if x1 is None or y1 is None or self._df is None:
            self.draw_idle()
            return

        x_min, x_max = sorted((x0, x1))
        y_min, y_max = sorted((y0, y1))

        # 筛选矩形范围内的所有点
        mask = (
            (self._df["RelX"] >= x_min)
            & (self._df["RelX"] <= x_max)
            & (self._df["RelY"] >= y_min)
            & (self._df["RelY"] <= y_max)
        )
        sids = self._df.loc[mask, "sample_id"].astype(int).tolist()
        if sids:
            self._selected_ids = set(sids)
            self._draw_selection()
            self.draw_idle()
            self.points_selected.emit(sids)
        else:
            self.draw_idle()

    def _do_pan(self, x: float, y: float) -> None:
        """执行视图平移。

        Parameters
        ----------
        x, y:
            当前鼠标位置的数据坐标。
        """
        if self._pan_start is None:
            return
        x0, y0 = self._pan_start
        dx = x0 - x
        dy = y0 - y
        self._ax.set_xlim(self._pan_xlim[0] + dx, self._pan_xlim[1] + dx)
        self._ax.set_ylim(self._pan_ylim[0] + dy, self._pan_ylim[1] + dy)
        self.draw_idle()

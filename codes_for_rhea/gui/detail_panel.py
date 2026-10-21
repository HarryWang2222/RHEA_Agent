"""详情面板，用于展示单点信息或多选统计汇总。

支持两种视图模式：
- 单点模式：以树形控件展示某一位点的全部字段（基本信息、力学性能、成分、物理描述符等）。
- 多选模式：以表格形式展示选中位点集合的均值、标准差、最小值、最大值统计。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes_for_rhea.gui.config import ELEMENTS, MECH_FEATURES, OUTPUT_DIR, TMP_DIR


class DetailPanel(QWidget):
    """右侧详情面板，负责渲染单点详情或多选统计。

    Attributes
    ----------
    _sample_name: str
        当前加载的样本名称，用于导出 CSV 命名。
    _mode: str
        当前视图模式，取值为 ``"single"`` 或 ``"multi"``。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._sample_name: str = ""
        self._multi_df: pd.DataFrame = pd.DataFrame()

        # 堆叠布局：容纳单点树与多选表格
        self._stack = QVBoxLayout(self)
        self._stack.setContentsMargins(4, 4, 4, 4)

        # -- 单点信息树控件
        self._single_tree = QTreeWidget()
        self._single_tree.setHeaderHidden(True)
        self._single_tree.setColumnCount(2)
        self._single_tree.setColumnWidth(0, 140)
        self._single_tree.setAlternatingRowColors(True)

        # -- 多选统计分组框与表格
        self._multi_group = QGroupBox("多选统计")
        self._multi_table = QTableWidget()
        self._multi_table.setColumnCount(5)
        self._multi_table.setHorizontalHeaderLabels(
            ["字段", "均值", "标准差", "最小值", "最大值"]
        )
        self._multi_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self._multi_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._multi_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        self._multi_count_label = QLabel("选中位点数: 0")
        self._export_btn = QPushButton("导出 CSV")
        self._export_btn.setToolTip("Export selected points to output/ or tmp/")
        self._export_btn.clicked.connect(self._on_export)

        multi_layout = QVBoxLayout(self._multi_group)
        multi_layout.addWidget(self._multi_count_label)
        multi_layout.addWidget(self._multi_table)
        multi_layout.addWidget(self._export_btn)

        # 将两种视图加入堆叠布局，并通过显式控制可见性切换
        self._stack.addWidget(self._single_tree)
        self._stack.addWidget(self._multi_group)

        self._mode: str = "single"
        self.clear()

    # ------------------------------------------------------------------ 公共接口
    def set_sample_name(self, name: str) -> None:
        """设置当前样本名称。

        Parameters
        ----------
        name:
            样本名称字符串。
        """
        self._sample_name = name

    def show_single(self, point_data: dict) -> None:
        """在树形控件中展示单个位点的全部字段信息。

        Parameters
        ----------
        point_data:
            包含该点所有字段的字典。
        """
        self._mode = "single"
        self._single_tree.setVisible(True)
        self._multi_group.setVisible(False)
        self._single_tree.clear()
        self.current_df = pd.DataFrame([point_data])

        # 基本信息节点
        basic = QTreeWidgetItem(self._single_tree, ["基本信息"])
        for key in ("sample_id", "RelX", "RelY"):
            if key in point_data:
                val = point_data[key]
                if key in ("RelX", "RelY"):
                    fmt = f"{float(val):.1f}"
                else:
                    fmt = str(val)
                QTreeWidgetItem(basic, [key, fmt])

        # 力学性能节点
        mech = QTreeWidgetItem(self._single_tree, ["力学性能"])
        for key in MECH_FEATURES:
            if key in point_data and point_data[key] is not None:
                val = point_data[key]
                unit = "GPa" if key in ("H", "M") else ""
                fmt = f"{val:.2f} {unit}".strip()
                QTreeWidgetItem(mech, [key, fmt])

        # 成分（at.%）节点
        comp = QTreeWidgetItem(self._single_tree, ["成分 (at.%)"])
        for elem in ELEMENTS:
            if elem in point_data and point_data[elem] is not None:
                QTreeWidgetItem(comp, [elem, f"{point_data[elem]:.2f}"])

        # 成分（wt.%）节点
        wt_keys = [f"{e}_wt" for e in ELEMENTS]
        if any(k in point_data and point_data[k] is not None for k in wt_keys):
            comp_wt = QTreeWidgetItem(self._single_tree, ["成分 (wt.%)"])
            for elem in ELEMENTS:
                k = f"{elem}_wt"
                if k in point_data and point_data[k] is not None:
                    QTreeWidgetItem(comp_wt, [elem, f"{point_data[k]:.2f}"])

        # 物理描述符节点
        desc_keys = [
            k
            for k in point_data.keys()
            if k not in ("sample_id", "RelX", "RelY")
            and not k.startswith("m_")
            and k not in MECH_FEATURES
            and k not in ELEMENTS
            and k not in wt_keys
        ]
        if desc_keys:
            desc = QTreeWidgetItem(self._single_tree, ["物理描述符"])
            for key in sorted(desc_keys):
                val = point_data[key]
                if val is None:
                    continue
                fmt = f"{val:.4f}" if isinstance(val, float) else str(val)
                QTreeWidgetItem(desc, [key, fmt])

        # 原始计数（merged_data）节点
        raw_keys = [k for k in point_data.keys() if k.startswith("m_")]
        if raw_keys:
            raw = QTreeWidgetItem(self._single_tree, ["原始计数 (merged_data)"])
            for key in sorted(raw_keys):
                val = point_data[key]
                if val is not None:
                    label = key[2:]  # 去掉 "m_" 前缀
                    QTreeWidgetItem(raw, [label, f"{val:.2f}"])

        # 展开所有顶层节点
        self._single_tree.expandToDepth(0)

    def show_multiple(self, df: pd.DataFrame) -> None:
        """以统计表格形式展示多选位点的聚合信息。

        Parameters
        ----------
        df:
            选中位点的子集 DataFrame。
        """
        self._mode = "multi"
        self._single_tree.setVisible(False)
        self._multi_group.setVisible(True)
        self._multi_df = df.copy()

        self._multi_count_label.setText(f"选中位点数: {len(df)}")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # 排除无意义的标识列
        numeric_cols = [c for c in numeric_cols if c != "sample_id"]

        self._multi_table.setRowCount(len(numeric_cols))
        for i, col in enumerate(numeric_cols):
            vals = df[col].dropna()
            self._multi_table.setItem(i, 0, QTableWidgetItem(col))
            self._multi_table.setItem(i, 1, QTableWidgetItem(f"{vals.mean():.3f}"))
            self._multi_table.setItem(i, 2, QTableWidgetItem(f"{vals.std():.3f}"))
            self._multi_table.setItem(i, 3, QTableWidgetItem(f"{vals.min():.3f}"))
            self._multi_table.setItem(i, 4, QTableWidgetItem(f"{vals.max():.3f}"))

    def clear(self) -> None:
        """重置为空白的单点视图。"""
        self._mode = "single"
        self._single_tree.setVisible(True)
        self._multi_group.setVisible(False)
        self._single_tree.clear()
        self._multi_df = pd.DataFrame()

    # ------------------------------------------------------------------ 私有方法
    def _on_export(self) -> None:
        """导出当前展示的数据为 CSV 文件。

        多选模式下导出统计子集；单点模式下导出当前点数据。
        保存路径仅限 ``OUTPUT_DIR`` 或 ``TMP_DIR`` 下，超出范围将重定向到 ``OUTPUT_DIR``。
        """
        df = self._multi_df if self._mode == "multi" else getattr(self, "current_df", pd.DataFrame())
        if df.empty:
            return

        default_name = f"{self._sample_name}_selected_points.csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 CSV",
            str(OUTPUT_DIR / default_name),
            "CSV Files (*.csv)",
        )
        if not path:
            return

        out_path = Path(path)
        # 限制只能写入允许的目录
        try:
            out_path.relative_to(OUTPUT_DIR)
        except ValueError:
            try:
                out_path.relative_to(TMP_DIR)
            except ValueError:
                # 若路径超出允许范围，重定向到 OUTPUT_DIR
                out_path = OUTPUT_DIR / default_name

        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        self._multi_count_label.setText(
            f"选中位点数: {len(self._multi_df)}  (已导出: {out_path.name})"
        )

"""样本选择控件，包含下拉框与加载按钮。

用户可通过下拉框浏览可用样本，点击加载按钮将所选样本送入主窗口进行展示。
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from codes_for_rhea.gui.data_loader import scan_samples


class SampleSelector(QWidget):
    """样本选择与加载控件。

    Signals
    -------
    sample_changed(str):
        下拉框当前文本发生变化时发出。
    load_requested(str):
        用户点击加载按钮时发出，携带当前选中的样本名称。
    """

    sample_changed = pyqtSignal(str)
    load_requested = pyqtSignal(str)

    def __init__(self, db_dir: Path, parent: QWidget | None = None) -> None:
        """初始化样本选择器。

        Parameters
        ----------
        db_dir:
            存放 DuckDB 数据库文件的目录，用于扫描可用样本。
        parent:
            父级 QWidget，默认为 None。
        """
        super().__init__(parent)
        self._db_dir = db_dir

        # 样本下拉框
        self._combo = QComboBox()
        self._combo.setMinimumWidth(180)
        self._combo.currentTextChanged.connect(self.sample_changed.emit)

        # 加载按钮
        self._load_btn = QPushButton("加载数据")
        self._load_btn.setToolTip("Load the selected sample into the viewer")
        self._load_btn.clicked.connect(self._on_load)

        # 水平布局：标签 + 下拉框 + 按钮
        layout = QHBoxLayout(self)
        layout.addWidget(QLabel("样本:"))
        layout.addWidget(self._combo, stretch=1)
        layout.addWidget(self._load_btn)
        layout.setContentsMargins(0, 0, 0, 0)

        # 初始化样本列表
        self.refresh_list()

    def refresh_list(self) -> None:
        """重新扫描 ``db_dir`` 并刷新下拉框中的样本列表。

        若刷新后当前选中的样本仍然可用，则保持选中状态。
        """
        current = self._combo.currentText()
        self._combo.blockSignals(True)
        self._combo.clear()

        try:
            samples = scan_samples(self._db_dir)
        except FileNotFoundError:
            samples = []

        for s in samples:
            self._combo.addItem(s)

        if current in samples:
            self._combo.setCurrentText(current)

        self._combo.blockSignals(False)

        # 若刷新后实际选中项发生变化，则发出信号
        if self._combo.currentText() != current:
            self.sample_changed.emit(self._combo.currentText())

    def current_sample(self) -> str:
        """返回当前下拉框中选中的样本名称。

        Returns
        -------
        str
            当前选中的样本名称；若下拉框为空则返回空字符串。
        """
        return self._combo.currentText()

    def _on_load(self) -> None:
        """加载按钮点击回调：发出 ``load_requested`` 信号。"""
        name = self.current_sample()
        if name:
            self.load_requested.emit(name)

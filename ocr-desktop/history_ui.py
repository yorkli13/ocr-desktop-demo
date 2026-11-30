"""Browse previous training and evaluation runs."""
from pathlib import Path

from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QAbstractItemView, QDialog, QHeaderView, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from workspace import EVALUATION_RUNS, RUNS_DIR, read_record, valid_weight


def run_folders(root):
    if not root.is_dir():
        return []
    return sorted((path for path in root.iterdir() if path.is_dir()), reverse=True)


def percent(section, name):
    value = section.get(name) if isinstance(section, dict) else None
    return f"{value:.2%}" if isinstance(value, (float, int)) else "—"


class HistoryDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.setWindowTitle("运行记录")
        self.resize(900, 520)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.train = self.make_table(("训练记录", "分支", "状态", "轮次", "权重"))
        self.evaluation = self.make_table(("评测记录", "图片数", "检测 F1", "裁图识别准确率", "端到端 F1"))
        self.tabs.addTab(self.train, "训练")
        self.tabs.addTab(self.evaluation, "评测")
        self.tabs.currentChanged.connect(self.refresh_actions)
        layout.addWidget(self.tabs)

        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.detail)

        buttons = QHBoxLayout()
        self.folder = QPushButton("打开结果文件夹")
        self.folder.clicked.connect(self.open_folder)
        self.apply_button = QPushButton("应用训练权重")
        self.apply_button.clicked.connect(self.apply_weight)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        buttons.addWidget(self.folder)
        buttons.addWidget(self.apply_button)
        buttons.addStretch()
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.populate()
        for table in (self.train, self.evaluation):
            if table.rowCount():
                table.selectRow(0)
        self.refresh_actions()

    def make_table(self, headings):
        table = QTableWidget(0, len(headings))
        table.setAlternatingRowColors(True)
        table.setHorizontalHeaderLabels(headings)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.verticalHeader().hide()
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.itemSelectionChanged.connect(self.refresh_actions)
        return table

    def add_row(self, table, folder, values):
        row = table.rowCount()
        table.insertRow(row)
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setData(Qt.UserRole, str(folder))
            table.setItem(row, column, item)

    def populate(self):
        for folder in run_folders(RUNS_DIR):
            branch = folder.name.split("-", 1)[0]
            record = read_record(folder / "run.json")
            checkpoint = folder / "best.pth"
            status = record.get("status") or ("有检查点" if checkpoint.is_file() else "无检查点")
            self.add_row(self.train, folder, (
                folder.name, branch.upper(), status, record.get("epochs", "—"),
                checkpoint.name if checkpoint.is_file() else "—",
            ))
        for folder in run_folders(EVALUATION_RUNS):
            data = read_record(folder / "metrics.json")
            self.add_row(self.evaluation, folder, (
                folder.name, data.get("images", "—"), percent(data.get("detection", {}), "hmean"),
                percent(data.get("recognition_ground_truth_crops", {}), "accuracy"),
                percent(data.get("end_to_end", {}), "hmean"),
            ))

    def selection(self):
        table = self.tabs.currentWidget()
        rows = table.selectionModel().selectedRows()
        return Path(rows[0].data(Qt.UserRole)) if rows else None

    def refresh_actions(self):
        path = self.selection()
        training = self.tabs.currentWidget() == self.train
        self.folder.setEnabled(path is not None)
        self.apply_button.setVisible(training)
        branch = path.name.split("-", 1)[0] if path else ""
        can_apply = (
            training and path is not None and branch in ("det", "rec")
            and valid_weight(path / "best.pth", branch)
        )
        self.apply_button.setEnabled(can_apply)
        if path is None:
            self.detail.setText("暂无记录。完成一次训练或评测后，结果会出现在这里。")
        elif training:
            self.detail.setText(str(path))
        else:
            metrics = read_record(path / "metrics.json")
            weights = metrics.get("weights") or {}
            self.detail.setText(
                f"DET：{weights.get('det', '—')}\nREC：{weights.get('rec', '—')}"
                if metrics else "这次运行尚无评测指标，请打开结果目录查看已有文件。"
            )

    def open_folder(self):
        path = self.selection()
        if path and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(self, "无法打开结果文件夹", str(path))

    def apply_weight(self):
        path = self.selection()
        if path:
            branch = path.name.split("-", 1)[0]
            if self.parent().apply_weight(branch, path / "best.pth"):
                self.accept()

"""Browse previous training and evaluation runs."""
from pathlib import Path

from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QAbstractItemView, QDialog, QHeaderView, QHBoxLayout, QLabel, QMessageBox,
    QFormLayout, QProgressBar, QPushButton, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from training_chart import TrainingChart
from workspace import EVALUATION_RUNS, PROJECT, RUNS_DIR, read_record, valid_weight


def run_folders(root):
    if not root.is_dir():
        return []
    return sorted((path for path in root.iterdir() if path.is_dir()), reverse=True)


def percent(section, name):
    value = section.get(name) if isinstance(section, dict) else None
    return f"{value:.2%}" if isinstance(value, (float, int)) else "—"


def training_branch(folder, record):
    for branch in ("det", "rec"):
        if record.get("branch") == branch or (folder / "hyps" / f"ocr_{branch}_config.yaml").is_file():
            return branch
    prefix = folder.name.split("-", 1)[0]
    return prefix if prefix in ("det", "rec") else ""


def training_weight(folder, branch):
    return next((path for path in (folder / "best.pth", folder / "best.kenexs")
                 if branch and valid_weight(path, branch)), None)


class HistoryDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.setWindowTitle("运行记录")
        self.resize(940, 720)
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
        self.chart = TrainingChart()
        layout.addWidget(self.chart)
        self.score_panel = QWidget()
        scores = QFormLayout(self.score_panel)
        self.score_bars = {}
        for label, section, metric in (
            ("检测 F1", "detection", "hmean"),
            ("检测召回率", "detection", "recall"),
            ("裁图识别准确率", "recognition_ground_truth_crops", "accuracy"),
            ("端到端 F1", "end_to_end", "hmean"),
        ):
            bar = QProgressBar()
            bar.setRange(0, 10000)
            scores.addRow(label, bar)
            self.score_bars[section, metric] = bar
        layout.addWidget(self.score_panel)

        buttons = QHBoxLayout()
        self.folder = QPushButton("打开结果文件夹")
        self.folder.clicked.connect(self.open_folder)
        self.apply_button = QPushButton("应用训练权重")
        self.apply_button.clicked.connect(self.apply_weight)
        self.review_button = QPushButton("查看错例")
        self.review_button.clicked.connect(self.open_review)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        buttons.addWidget(self.folder)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.review_button)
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
            for path in (folder, *run_folders(folder)):
                record = read_record(path / "run.json")
                branch = training_branch(path, record)
                if not branch:
                    continue
                checkpoint = training_weight(path, branch)
                status = record.get("status") or ("有检查点" if checkpoint else "无检查点")
                self.add_row(self.train, path, (
                    path.relative_to(RUNS_DIR).as_posix(), branch.upper(), status,
                    record.get("epochs", "—"), checkpoint.name if checkpoint else "—",
                ))
        for root in (EVALUATION_RUNS, PROJECT / "results"):
            for folder in run_folders(root):
                if folder.name.startswith("ocr-evaluation-"):
                    continue
                variants = [path for path in run_folders(folder) if (path / "metrics.json").is_file()]
                for path in variants or [folder]:
                    data = read_record(path / "metrics.json")
                    if not data:
                        continue
                    self.add_row(self.evaluation, path, (
                        path.relative_to(root).as_posix(), data.get("images", "—"),
                        percent(data.get("detection", {}), "hmean"),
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
        self.review_button.setVisible(not training)
        can_review = bool(path and (path / "review.json").is_file())
        self.review_button.setEnabled(can_review)
        self.review_button.setToolTip("" if can_review else "重新运行评测生成逐图错例记录")
        record = read_record(path / "run.json") if training and path else {}
        branch = training_branch(path, record) if training and path else ""
        self.apply_button.setEnabled(bool(path and training_weight(path, branch)))
        self.chart.setVisible(bool(training and path))
        self.score_panel.setVisible(bool(not training and path))
        if training and path:
            self.chart.reset(branch)
            try:
                self.chart.consume((path / "train.log").read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines())
            except OSError:
                pass
        if path is None:
            self.detail.setText("暂无记录。完成一次训练或评测后，结果会出现在这里。")
        elif training:
            dimensions = (f"输入尺寸（高 × 宽） {record['height']} × {record['width']} px\n"
                          if "height" in record and "width" in record else "")
            self.detail.setText(f"{dimensions}{path}")
        else:
            metrics = read_record(path / "metrics.json")
            weights = metrics.get("weights") or {}
            for (section, metric), bar in self.score_bars.items():
                values = metrics.get(section) or {}
                value = values.get(metric)
                bar.setValue(round(value * 10000) if isinstance(value, (int, float)) else 0)
                bar.setFormat(percent(values, metric))
            self.detail.setText(
                f"数据：{metrics.get('dataset', '—')}\nDET：{weights.get('det', '—')}\nREC：{weights.get('rec', '—')}"
                if metrics else "这次运行尚无评测指标，请打开结果目录查看已有文件。"
            )

    def open_review(self):
        path = self.selection()
        if path:
            self.parent().open_review(path)

    def open_folder(self):
        path = self.selection()
        if path and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(self, "无法打开结果文件夹", str(path))

    def apply_weight(self):
        path = self.selection()
        if path:
            branch = training_branch(path, read_record(path / "run.json"))
            weight = training_weight(path, branch)
            if weight and self.parent().apply_weight(branch, weight):
                self.accept()

"""PyQt5 controls for launching and monitoring OCR training."""
import codecs
import json
from datetime import datetime
from pathlib import Path
import sys

import yaml

from PyQt5.QtCore import QProcess, QProcessEnvironment
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QVBoxLayout, QWidget,
)


from workspace import APP_DIR, DATASETS, PROJECT, RUNS_DIR, settings

AUGMENTATIONS = {
    "EastRandomCropData": "随机裁剪", "Resize": "随机缩放", "Affine": "旋转",
    "Fliplr": "水平翻转", "distort_prob": "文字变形", "reverse_prob": "反色",
    "cut_prob": "遮挡", "noise_prob": "噪声", "perspective_prob": "透视变换",
    "stretch_prob": "拉伸", "jitter_prob": "抖动", "blur_prob": "模糊",
    "crop_prob": "边缘裁剪", "hsv_aug_prob": "色彩扰动", "RecConAug": "文本拼接",
}
PARAMETERS = {
    "p": "概率", "prob": "概率", "max_tries": "尝试次数",
    "min_crop_side_ratio": "最小边长比例", "keep_ratio": "保留宽高比",
    "size": "缩放比例", "rotate": "角度", "mask_height": "遮挡高度",
    "mask_width": "遮挡宽度", "top_num": "裁剪像素", "delta": "色彩偏移",
    "ext_data_num": "拼接样本数",
}


def parameter_widget(key, value):
    if isinstance(value, bool):
        widget = QCheckBox()
        widget.setChecked(value)
        return widget, widget.isChecked
    if isinstance(value, int) and key != "rotate":
        widget = QSpinBox()
        widget.setRange(1 if key in {"max_tries", "ext_data_num"} else 0, 9999)
    else:
        widget = QDoubleSpinBox()
        widget.setDecimals(3)
        low, high = {
            "p": (0, 1), "prob": (0, 1), "min_crop_side_ratio": (0.001, 1),
            "size": (0.001, 10), "rotate": (-180, 180), "delta": (-1, 1),
        }[key]
        widget.setRange(low, high)
        widget.setSingleStep(0.05)
    widget.setValue(value)
    return widget, widget.value


class TrainingDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.setWindowTitle("OCR 模型训练")
        self.resize(780, 640)
        self.preferences = settings()
        self.output = None
        self.branch_configs = {}
        self.active_branch = None
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(environment)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)

        layout = QVBoxLayout(self)
        self.form = QFormLayout()
        self.branch = QComboBox()
        self.branch.addItem("文本检测（DET）", "det")
        self.branch.addItem("文本识别（REC）", "rec")
        self.form.addRow("训练任务", self.branch)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 10000)
        self.epochs.setValue(self.preferences.value("training/epochs", 500, type=int))
        self.form.addRow("训练轮次", self.epochs)
        layout.addLayout(self.form)
        self.data_note = QLabel()
        self.data_note.setWordWrap(True)
        layout.addWidget(self.data_note)
        layout.addWidget(QLabel("数据增强"))
        self.augmentations = QScrollArea()
        self.augmentations.setWidgetResizable(True)
        self.augmentations.setMinimumHeight(180)
        layout.addWidget(self.augmentations, stretch=2)
        self.branch.setCurrentIndex(1 if self.preferences.value("training/branch") == "rec" else 0)
        self.branch.currentIndexChanged.connect(self.load_branch)
        self.load_branch()
        controls = QHBoxLayout()
        self.start_button = QPushButton("开始训练")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("停止训练")
        self.stop_button.clicked.connect(self.stop)
        self.use_button = QPushButton("用本次权重做识别")
        self.use_button.clicked.connect(self.use_checkpoint)
        self.use_button.setEnabled(False)
        for button in (self.start_button, self.stop_button, self.use_button):
            controls.addWidget(button)
        controls.addStretch()
        layout.addLayout(controls)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status = QLabel("可直接开始训练")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.document().setMaximumBlockCount(800)
        layout.addWidget(self.log, stretch=1)
        self.set_running(False)

    def load_branch(self):
        if self.active_branch is not None:
            self.update_augmentations()
        branch = self.branch.currentData()
        self.active_branch = branch
        if branch not in self.branch_configs:
            config = PROJECT / "models" / branch / "hyps" / f"ocr_{branch}_aug_params.yaml"
            defaults = yaml.safe_load(config.read_text(encoding="utf-8"))
            saved_yaml = self.preferences.value(f"training/augmentation/{branch}", "", type=str)
            if saved_yaml:
                try:
                    saved = yaml.safe_load(saved_yaml)
                except yaml.YAMLError:
                    saved = None
                if isinstance(saved, dict):
                    for name in AUGMENTATIONS:
                        item = saved.get(name)
                        if name in defaults and isinstance(item, dict) and item.keys() == defaults[name].keys():
                            defaults[name] = item
            self.branch_configs[branch] = defaults
        self.aug_config = self.branch_configs[branch]
        self.aug_fields = {}
        content = QWidget()
        form = QVBoxLayout(content)
        for name, title in AUGMENTATIONS.items():
            if name not in self.aug_config:
                continue
            settings = self.aug_config[name]
            row = QHBoxLayout()
            enabled = QCheckBox(title)
            enabled.setChecked(settings["check"])
            enabled.setMinimumWidth(118)
            row.addWidget(enabled)
            options = QWidget()
            fields = QHBoxLayout(options)
            fields.setContentsMargins(0, 0, 0, 0)
            getters = {}
            for key, value in settings["T"].items():
                fields.addWidget(QLabel(PARAMETERS[key]))
                values = value if isinstance(value, list) else [value]
                value_getters = []
                for item in values:
                    widget, getter = parameter_widget(key, item)
                    widget.setToolTip(f"{title} · {PARAMETERS[key]}")
                    fields.addWidget(widget)
                    value_getters.append(getter)
                getters[key] = (isinstance(value, list), value_getters)
            fields.addStretch()
            options.setEnabled(enabled.isChecked())
            enabled.toggled.connect(options.setEnabled)
            row.addWidget(options, stretch=1)
            form.addLayout(row)
            self.aug_fields[name] = (enabled, getters)
        form.addStretch()
        self.augmentations.setWidget(content)
        split = DATASETS[branch] / f"{branch}_split"
        try:
            counts = [
                sum(bool(line.strip()) for line in (split / f"{kind}.txt").read_text(encoding="utf-8-sig").splitlines())
                for kind in ("train", "val")
            ]
            message = f"已配好工业 OCR 数据 · 训练 {counts[0]} 张 · 验证 {counts[1]} 张"
        except OSError:
            message = "预配数据集不可用，请检查磁盘路径。"
        self.data_note.setText(message)
        self.data_note.setToolTip(str(DATASETS[branch]))

    def update_augmentations(self, validate=False):
        for name, (enabled, getters) in self.aug_fields.items():
            settings = self.aug_config[name]
            settings["check"] = enabled.isChecked()
            for key, (is_range, fields) in getters.items():
                values = [field() for field in fields]
                if validate and is_range and values[0] > values[1]:
                    raise ValueError(f"{AUGMENTATIONS[name]}的{PARAMETERS[key]}下限不能大于上限。")
                settings["T"][key] = values if is_range else values[0]

    def set_running(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        for field in (self.branch, self.epochs, self.augmentations):
            field.setEnabled(not running)

    def start(self):
        self.run_branch = self.branch.currentData()
        dataset = DATASETS[self.run_branch]
        if not dataset.is_dir():
            self.status.setText(f"预配数据集不可用：{dataset}")
            return
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.output = RUNS_DIR / f"{self.run_branch}-{timestamp}"
        try:
            self.update_augmentations(validate=True)
            self.output.mkdir(parents=True, exist_ok=False)
            augmentation = self.output / f"ocr_{self.run_branch}_aug_params.yaml"
            augmentation.write_text(yaml.safe_dump(self.aug_config, sort_keys=False), encoding="utf-8")
            self.record = {
                "branch": self.run_branch, "epochs": self.epochs.value(), "dataset": str(dataset),
            }
            self.write_status("已启动")
            self.save_preferences()
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        self.log.clear()
        self.progress.setValue(0)
        self.use_button.setEnabled(False)
        self.set_running(True)
        self.status.setText(f"正在训练 · {self.output}")
        self.process.start(sys.executable, [
            "-B", "-u", str(Path(__file__).with_name("train_job.py")),
            self.run_branch, str(dataset), str(self.output),
            "--epochs", str(self.epochs.value()), "--augmentation", str(augmentation),
        ])

    def save_preferences(self):
        self.update_augmentations()
        self.preferences.setValue("training/branch", self.active_branch)
        self.preferences.setValue("training/epochs", self.epochs.value())
        for branch, config in self.branch_configs.items():
            self.preferences.setValue(f"training/augmentation/{branch}", yaml.safe_dump(config, sort_keys=False))

    def write_status(self, status):
        self.record["status"] = status
        (self.output / "run.json").write_text(
            json.dumps(self.record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def record_status(self, status):
        try:
            self.write_status(status)
        except OSError as error:
            self.log.appendPlainText(f"无法记录运行状态：{error}")

    def read_output(self, final=False):
        text = self.decoder.decode(bytes(self.process.readAllStandardOutput()), final=final)
        lines = (self.pending + text).replace("\r", "").split("\n")
        self.pending = lines.pop()
        if final and self.pending:
            lines.append(self.pending)
        for line in lines:
            progress = line.removeprefix("OCR_PROGRESS ")
            if progress != line and progress.isdecimal():
                self.progress.setValue(int(progress))
            elif line:
                self.log.appendPlainText(line)

    def stop(self):
        try:
            (self.output / ".stop").touch()
        except OSError as error:
            self.status.setText(f"无法请求停止：{error}")
            return
        self.stop_button.setEnabled(False)
        self.status.setText("已请求停止，等待当前训练步骤结束。")

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.set_running(False)
            self.record_status("启动失败")
            self.status.setText(f"无法启动训练：{self.process.errorString()}")

    def finished(self, code, exit_status):
        self.read_output(final=True)
        self.set_running(False)
        checkpoint = self.output / "best.pth"
        self.use_button.setEnabled(checkpoint.is_file())
        if exit_status == QProcess.NormalExit and code == 0:
            self.progress.setValue(100)
            status = "训练完成"
        elif exit_status == QProcess.NormalExit and code == 2:
            status = "训练已停止"
        else:
            status = "训练失败，请查看日志"
        self.record_status(status)
        self.status.setText(f"{status} · {self.output}")

    def use_checkpoint(self):
        if self.parent().apply_weight(self.run_branch, self.output / "best.pth"):
            self.save_preferences()
            self.accept()

    def reject(self):
        if self.process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "训练正在运行", "请先停止训练，或等训练完成。")
            return
        self.save_preferences()
        super().reject()

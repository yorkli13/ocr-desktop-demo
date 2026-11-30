"""PyQt5 desktop interface for the existing PP-OCRv3 demo."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PyQt5.QtCore import QPointF, QSize, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QImageReader, QKeySequence, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QFileDialog, QFrame, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QShortcut, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView,
)


from history_ui import HistoryDialog
from training_ui import TrainingDialog
from workspace import APP_DIR, EVALUATION_RUNS, IMAGE_EXTENSIONS, PROJECT, default_weight, settings, valid_weight


def run_project(script, *options):
    result = subprocess.run(
        [sys.executable, "-B", str(PROJECT / script), *map(str, options)],
        capture_output=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        lines = (result.stderr.strip() or result.stdout.strip()).splitlines()
        raise RuntimeError(lines[-1] if lines else f"退出代码 {result.returncode}")


def run_predictions(images, output, weights):
    run_project("demo.py", "--images", images, "--output", output,
                "--det", weights["det"], "--rec", weights["rec"])


def recognize(path, weights):
    with tempfile.TemporaryDirectory(prefix="ocr-desktop-") as folder:
        workspace = Path(folder)
        images = workspace / "images"
        images.mkdir()
        input_name = path.with_suffix(".jpg").name if path.suffix.lower() == ".jpeg" else path.name
        shutil.copyfile(path, images / input_name)
        run_predictions(images, workspace, weights)
        return json.loads((workspace / "infer_results.json").read_text(encoding="utf-8"))[input_name]


def evaluate(weights):
    dataset = PROJECT / "datasets/svhn/test"
    output = EVALUATION_RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    run_predictions(dataset / "rgb", output, weights)
    run_project("evaluate.py", "--dataset", dataset, "--results", output, "--rec", weights["rec"])
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    metrics["weights"] = {branch: str(weight) for branch, weight in weights.items()}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics, output


class ImagePreview(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setObjectName("preview")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumSize(QSize(320, 250))
        self.boxes = []
        self.has_image = False
        placeholder = self.scene().addSimpleText("将图片拖到这里，或点击「打开图片」")
        placeholder.setBrush(QColor("#cbd5e1"))

    def show_image(self, pixmap):
        scene = self.scene()
        scene.clear()
        image = scene.addPixmap(pixmap)
        scene.setSceneRect(image.boundingRect())
        self.boxes.clear()
        self.has_image = True
        self.fitInView(scene.sceneRect(), Qt.KeepAspectRatio)

    def show_boxes(self, coordinates):
        scene = self.scene()
        for outline, label in self.boxes:
            scene.removeItem(outline)
            scene.removeItem(label)
        self.boxes.clear()
        for index, box in enumerate(coordinates, 1):
            polygon = QPolygonF([QPointF(x, y) for x, y in box])
            outline = scene.addPolygon(polygon)
            label = scene.addSimpleText(str(index), QFont("Segoe UI", 11, QFont.Bold))
            label.setPos(polygon[0])
            label.setFlag(label.ItemIgnoresTransformations)
            self.boxes.append((outline, label))
        self.highlight(-1)

    def highlight(self, selected):
        for row, (outline, label) in enumerate(self.boxes):
            color = QColor("#fbbf24" if row == selected else "#2dd4bf")
            pen = QPen(color, 3 if row == selected else 2)
            pen.setCosmetic(True)
            outline.setPen(pen)
            label.setBrush(color)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.has_image:
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)


class OcrWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.path = self.prediction = self.job = None
        self.preferences = settings()
        self.weights = {}
        for branch in ("det", "rec"):
            default = default_weight(branch)
            saved = Path(self.preferences.value(f"weights/{branch}", str(default), type=str))
            self.weights[branch] = saved if valid_weight(saved, branch) else default
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.poll)
        self.setWindowTitle("OCR 工作台 · PP-OCRv3")
        self.setAcceptDrops(True)
        self.resize(1080, 680)
        self.setMinimumSize(760, 490)

        body = QWidget()
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 18, 20, 14)
        layout.setSpacing(12)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 16, 12)
        title = QLabel("OCR 工作台")
        title.setObjectName("workspaceTitle")
        header_layout.addWidget(title)
        self.weight_status = QLabel()
        self.weight_status.setObjectName("weightStatus")
        self.weight_status.setWordWrap(True)
        self.refresh_weight_status()
        header_layout.addWidget(self.weight_status)
        layout.addWidget(header)

        bar = QHBoxLayout()
        self.open_button = QPushButton("打开图片")
        self.open_button.clicked.connect(self.open_image)
        self.train_button = QPushButton("训练模型")
        self.train_button.clicked.connect(self.open_training)
        self.run_button = QPushButton("开始识别")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.start)
        self.run_button.setEnabled(False)
        self.export_button = QPushButton("导出 JSON")
        self.export_button.clicked.connect(self.export)
        self.export_button.setEnabled(False)
        self.copy_button = QPushButton("复制文本")
        self.copy_button.clicked.connect(self.copy_text)
        self.copy_button.setEnabled(False)
        self.history_button = QPushButton("运行记录")
        self.history_button.clicked.connect(self.open_history)
        self.weights_button = QPushButton("加载权重")
        menu = QMenu(self.weights_button)
        menu.addAction("加载检测权重（DET）", lambda: self.choose_weight("det"))
        menu.addAction("加载识别权重（REC）", lambda: self.choose_weight("rec"))
        menu.addSeparator()
        menu.addAction("恢复默认权重", self.reset_weights)
        self.weights_button.setMenu(menu)
        self.evaluate_button = QPushButton("评测模型")
        self.evaluate_button.setToolTip("用当前 DET 和 REC 权重评测固定 SVHN 300 张测试集")
        self.evaluate_button.clicked.connect(self.start_evaluation)
        self.actions = (self.open_button, self.run_button, self.copy_button, self.export_button,
                        self.train_button, self.weights_button, self.evaluate_button, self.history_button)
        for button in self.actions[:4]:
            bar.addWidget(button)
        bar.addStretch()
        for button in self.actions[4:]:
            bar.addWidget(button)
        layout.addLayout(bar)
        for key, button in (("Ctrl+O", self.open_button), ("Ctrl+Return", self.run_button),
                            ("Ctrl+Shift+C", self.copy_button), ("Ctrl+S", self.export_button)):
            button.setToolTip(key)
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(button.click)

        self.preview = ImagePreview()
        self.table = QTableWidget(0, 3)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels(["框", "识别文本", "置信度"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 54)
        self.table.setColumnWidth(2, 85)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.highlight_selection)
        panels = QSplitter(Qt.Horizontal)
        panels.setChildrenCollapsible(False)
        for heading, widget in (("图像预览", self.preview), ("识别结果", self.table)):
            panel = QWidget()
            column = QVBoxLayout(panel)
            column.setContentsMargins(0, 0, 0, 0)
            label = QLabel(heading)
            label.setObjectName("sectionTitle")
            column.addWidget(label)
            column.addWidget(widget, stretch=1)
            panels.addWidget(panel)
        panels.setSizes([615, 415])
        layout.addWidget(panels, stretch=1)
        footer = QHBoxLayout()
        self.status = QLabel("打开或拖入一张图片开始识别。")
        self.status.setObjectName("jobStatus")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, stretch=1)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(120)
        self.busy.setVisible(False)
        footer.addWidget(self.busy)
        layout.addLayout(footer)

    def dragEnterEvent(self, event):
        if not self.job and self.dropped_image(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = self.dropped_image(event.mimeData())
        if path and not self.job:
            self.load_image(path)
            event.acceptProposedAction()

    @staticmethod
    def dropped_image(mime):
        urls = mime.urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            path = Path(urls[0].toLocalFile())
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
                return path
        return None

    def copy_text(self):
        if self.prediction is None:
            return
        text = "\n".join(line for line in self.prediction.get("text", []) if line)
        if text:
            QApplication.clipboard().setText(text)
            self.status.setText("已复制识别文本。")

    def open_history(self):
        HistoryDialog(self).exec_()

    def open_image(self):
        filename, _ = QFileDialog.getOpenFileName(self, "打开图片", self.preferences.value("last_image_dir", "", type=str), "图片 (*.png *.jpg *.jpeg *.bmp)")
        if filename:
            self.load_image(Path(filename))

    def refresh_weight_status(self):
        summary = []
        for branch, path in self.weights.items():
            label = "默认权重" if path == default_weight(branch) else f"{path.parent.name} / {path.name}"
            summary.append(f"{branch.upper()}：{label}")
        self.weight_status.setText("  ·  ".join(summary))
        self.weight_status.setToolTip("\n".join(str(path) for path in self.weights.values()))

    def invalidate_prediction(self):
        self.prediction = None
        self.table.setRowCount(0)
        self.preview.show_boxes([])
        self.export_button.setEnabled(False)
        self.copy_button.setEnabled(False)
        self.refresh_weight_status()
        self.status.setText("权重已更新。" + ("可开始识别或运行评测。" if self.path else "可打开图片或运行评测。"))

    def choose_weight(self, branch):
        filename, _ = QFileDialog.getOpenFileName(
            self, f"加载 {branch.upper()} 权重", str(self.weights[branch].parent), "PyTorch 权重 (*.pth)"
        )
        if not filename:
            return
        self.apply_weight(branch, Path(filename).resolve())

    def apply_weight(self, branch, weight):
        if not valid_weight(weight, branch):
            QMessageBox.warning(self, "无法加载权重", f"请选择 {branch.upper()} 的 .pth 文件，并保留旁边的 hyps 配置。")
            return False
        self.weights[branch] = weight
        self.preferences.setValue(f"weights/{branch}", str(weight))
        self.invalidate_prediction()
        return True

    def reset_weights(self):
        for branch in self.weights:
            self.weights[branch] = default_weight(branch)
            self.preferences.remove(f"weights/{branch}")
        self.invalidate_prediction()

    def open_training(self):
        TrainingDialog(self).exec_()

    def load_image(self, path):
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            QMessageBox.warning(self, "无法打开图片", reader.errorString())
            return
        self.path, self.prediction = path, None
        self.preferences.setValue("last_image_dir", str(path.parent))
        self.copy_button.setEnabled(False)
        self.table.setRowCount(0)
        self.preview.show_image(QPixmap.fromImage(image))
        self.run_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.status.setText(f"{path.name} · {image.width()} × {image.height()} · 等待识别")

    def highlight_selection(self):
        selection = self.table.selectedItems()
        self.preview.highlight(selection[0].row() if selection else -1)

    def start(self):
        self.begin_job("识别", recognize, self.path,
                       message=f"{self.path.name} · 正在检测和识别…")

    def start_evaluation(self):
        self.begin_job("评测", evaluate, message="正在评测 SVHN 300 张测试图…")

    def begin_job(self, name, function, *args, message):
        for button in self.actions:
            button.setEnabled(False)
        self.busy.setVisible(True)
        self.job_name = name
        self.status.setText(message)
        self.job = self.worker.submit(function, *args, self.weights.copy())
        self.timer.start()

    def poll(self):
        if not self.job.done():
            return
        self.timer.stop()
        self.busy.setVisible(False)
        job, self.job = self.job, None
        for button in self.actions:
            button.setEnabled(True)
        self.run_button.setEnabled(self.path is not None)
        self.export_button.setEnabled(self.prediction is not None)
        self.copy_button.setEnabled(bool(self.prediction and any(self.prediction.get("text", []))))
        try:
            result = job.result()
        except Exception as error:
            self.status.setText(f"{self.job_name}失败，可检查数据和权重后重试。")
            QMessageBox.warning(self, f"{self.job_name}失败", str(error))
            return
        if self.job_name == "评测":
            self.show_evaluation(*result)
        else:
            self.show_prediction(result)

    def show_evaluation(self, metrics, output):
        det = metrics["detection"]
        rec = metrics["recognition_ground_truth_crops"]
        end_to_end = metrics["end_to_end"]
        self.status.setText(f"SVHN 评测完成 · DET F1 {det['hmean']:.2%} · REC {rec['accuracy']:.2%}")
        QMessageBox.information(self, "SVHN 评测结果", "\n".join((
            f"固定测试集：{metrics['images']} 张短数字图",
            f"检测：精确率 {det['precision']:.2%}，召回率 {det['recall']:.2%}，F1 {det['hmean']:.2%}",
            f"标注框识别：整串准确率 {rec['accuracy']:.2%}（{rec['exact_matches']} / {rec['words']}）",
            f"整图端到端：F1 {end_to_end['hmean']:.2%}，正确 {metrics['end_to_end_matches']} 个号码",
            f"结果目录：{output}",
        )))

    def show_prediction(self, prediction):
        self.prediction = prediction
        self.table.setRowCount(0)
        texts = zip(prediction.get("text", []), prediction.get("text_score", []), strict=True)
        for row, (text, score) in enumerate(texts):
            self.table.insertRow(row)
            for column, value in enumerate((str(row + 1), text or "（空）", f"{score:.1%}")):
                self.table.setItem(row, column, QTableWidgetItem(value))
        boxes = prediction.get("box", [])
        self.preview.show_boxes(boxes)
        summary = f"{len(boxes)} 个文字框" if boxes else "未检测到文字"
        self.status.setText(f"{self.path.name} · {summary}")
        self.export_button.setEnabled(True)
        self.copy_button.setEnabled(any(prediction.get("text", [])))

    def export(self):
        filename, _ = QFileDialog.getSaveFileName(self, "导出识别结果", f"{self.path.stem}-ocr.json", "JSON (*.json)")
        if filename:
            target = Path(filename)
            if not target.suffix:
                target = target.with_suffix(".json")
            try:
                target.write_text(
                    json.dumps({self.path.name: self.prediction}, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except OSError as error:
                QMessageBox.warning(self, "无法导出", str(error))
                return
            self.status.setText(f"已导出 {target.name}")

    def closeEvent(self, event):
        if self.job is not None:
            self.status.setText(f"正在{self.job_name}，完成后即可关闭。")
            event.ignore()
            return
        self.worker.shutdown(wait=False)
        super().closeEvent(event)


if __name__ == "__main__":
    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    application.setStyleSheet((APP_DIR / "style.qss").read_text(encoding="utf-8-sig"))
    application.setFont(QFont("Microsoft YaHei UI", 10))
    window = OcrWindow()
    window.show()
    sys.exit(application.exec_())

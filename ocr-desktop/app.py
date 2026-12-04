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
from threading import Event
from queue import Empty, SimpleQueue

from PyQt5.QtCore import QPointF, QSignalBlocker, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImageReader, QKeySequence, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QAction, QAbstractItemView, QApplication, QDialog, QFileDialog, QFrame, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QShortcut, QSplitter,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget, QHeaderView,
)


from annotation_ui import AnnotationDialog
from history_ui import HistoryDialog
from label_files import read_labels
from review_ui import ReviewDialog
from training_ui import TrainingDialog
from workspace import APP_DIR, EVALUATION_RUNS, ICDAR, IMAGE_EXTENSIONS, PROJECT, default_weight, read_record, settings, valid_weight


class EvaluationCancelled(Exception):
    pass


def run_project(script, *options, cancel=None):
    command = [sys.executable, "-B", str(PROJECT / script), *map(str, options)]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        while True:
            if cancel is not None and cancel.is_set():
                process.kill()
                process.communicate()
                raise EvaluationCancelled
            try:
                stdout, stderr = process.communicate(timeout=0.25 if cancel is not None else None)
                break
            except subprocess.TimeoutExpired:
                continue
        if process.returncode:
            lines = (stderr.strip() or stdout.strip()).splitlines()
            raise RuntimeError(lines[-1] if lines else f"退出代码 {process.returncode}")


def run_predictions(images, output, weights, *, cancel=None):
    run_project("demo.py", "--images", images, "--output", output,
                "--det", weights["det"], "--rec", weights["rec"], cancel=cancel)


def recognize(path, weights):
    with tempfile.TemporaryDirectory(prefix="ocr-desktop-") as folder:
        workspace = Path(folder)
        images = workspace / "images"
        images.mkdir()
        input_name = path.with_suffix(".jpg").name if path.suffix.lower() == ".jpeg" else path.name
        shutil.copyfile(path, images / input_name)
        run_predictions(images, workspace, weights)
        prediction = json.loads((workspace / "infer_results.json").read_text(encoding="utf-8"))[input_name]
        if len(prediction.get("text", [])) != len(prediction.get("text_score", [])):
            raise ValueError("OCR result contains mismatched text and confidence counts.")
        return prediction


def evaluate(weights, *, cancel=None, progress=None, manifest=None):
    if manifest is not None:
        manifest = manifest.resolve()
    dataset = ICDAR / "test"
    EVALUATION_RUNS.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with tempfile.TemporaryDirectory(prefix="ocr-evaluation-", dir=EVALUATION_RUNS) as staging:
        output = Path(staging)
        if manifest:
            evaluate_manifest(manifest, output, weights, cancel, progress)
        else:
            run_predictions(dataset / "rgb", output, weights, cancel=cancel)
            if progress is not None:
                progress.put("ICDAR 2013 · 正在计算检测指标和裁图识别准确率（2 / 2）")
            run_project("evaluate.py", "--dataset", dataset, "--results", output,
                        "--rec", weights["rec"], cancel=cancel)
        metrics_file = output / "metrics.json"
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        metrics["dataset"] = str(manifest) if manifest else "ICDAR 2013 官方测试集"
        metrics["weights"] = {branch: str(weight) for branch, weight in weights.items()}
        metrics_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        if cancel is not None and cancel.is_set():
            raise EvaluationCancelled
        # A run only appears in history after all outputs are ready.
        target = EVALUATION_RUNS / name
        output.rename(target)
    return metrics, target


def evaluate_manifest(manifest, output, weights, cancel, progress):
    labels = read_labels(manifest)
    if not labels:
        raise ValueError("标注文件没有图片。")
    if any(not row["transcription"].strip() for rows in labels.values() for row in rows):
        raise ValueError("评测标注包含空文字框，请补全标注后重试。")
    with tempfile.TemporaryDirectory(prefix="ocr-test-images-") as staging:
        scratch = Path(staging)
        images = scratch / "images"
        images.mkdir()
        # Preserve the manifest keys used to load ground truth and locate review images.
        names = {}
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            if cancel is not None and cancel.is_set():
                raise EvaluationCancelled
            original = line.split("\t", 1)[0]
            source = (manifest.parent / original).resolve()
            if source.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"不支持的评测图片格式：{source}")
            extension = ".jpg" if source.suffix.lower() == ".jpeg" else source.suffix.lower()
            target = f"{len(names):06}{extension}"
            names[original] = target
            shutil.copyfile(source, images / target)
        mapping = output / "image-map.json"
        mapping.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
        run_predictions(images, output, weights, cancel=cancel)
        if progress is not None:
            progress.put(f"{manifest.name} · 正在计算检测指标和裁图识别准确率（2 / 2）")
        run_project("evaluate.py", "--manifest", manifest, "--image-map", mapping,
                    "--results", output, "--rec", weights["rec"], cancel=cancel)


class ImagePreview(QGraphicsView):
    view_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setObjectName("preview")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setToolTip("Ctrl+滚轮缩放，按住鼠标中键拖动")
        self.setMinimumSize(QSize(320, 250))
        self.boxes = []
        self.has_image = False
        self.zoom_steps = 0
        self.pan_origin = None
        self.horizontalScrollBar().valueChanged.connect(self.view_changed)
        self.verticalScrollBar().valueChanged.connect(self.view_changed)
        placeholder = self.scene().addSimpleText("将图片拖到这里，或点击「打开图片」")
        placeholder.setBrush(QColor("#cbd5e1"))

    def show_image(self, pixmap):
        scene = self.scene()
        scene.clear()
        image = scene.addPixmap(pixmap)
        scene.setSceneRect(image.boundingRect())
        self.boxes.clear()
        self.has_image = True
        self.fit_image()

    def clear_image(self, message):
        self.scene().clear()
        self.boxes.clear()
        self.has_image = False
        self.resetTransform()
        self.scene().setSceneRect(0, 0, 0, 0)
        if message:
            placeholder = self.scene().addSimpleText(message)
            placeholder.setBrush(QColor("#cbd5e1"))

    def fit_image(self):
        if self.has_image:
            with QSignalBlocker(self):
                self.zoom_steps = 0
                self.resetTransform()
                self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
            self.view_changed.emit()

    def wheelEvent(self, event):
        if self.has_image and event.modifiers() & Qt.ControlModifier:
            steps = event.angleDelta().y() / 120
            desired = max(0, min(18, self.zoom_steps + steps))
            if desired == 0:
                self.fit_image()
            elif desired != self.zoom_steps:
                factor = 1.2 ** (desired - self.zoom_steps)
                with QSignalBlocker(self):
                    self.scale(factor, factor)
                    self.zoom_steps = desired
                self.view_changed.emit()
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event):
        if self.has_image and event.button() == Qt.MiddleButton:
            self.pan_origin = event.pos()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pan_origin is not None:
            delta = event.pos() - self.pan_origin
            self.pan_origin = event.pos()
            horizontal, vertical = self.horizontalScrollBar(), self.verticalScrollBar()
            horizontal.setValue(horizontal.value() - delta.x())
            vertical.setValue(vertical.value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.pan_origin is not None and event.button() == Qt.MiddleButton:
            self.pan_origin = None
            self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def reveal_box(self, index):
        if 0 <= index < len(self.boxes):
            self.ensureVisible(self.boxes[index][0], 12, 12)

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
        if self.has_image and not self.zoom_steps:
            self.fit_image()


class OcrWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.path = self.prediction = self.job = self.evaluation_cancel = None
        self.evaluation_updates = SimpleQueue()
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
        self.evaluate_button = QToolButton()
        self.evaluate_button.setText("评测模型")
        self.evaluate_button.setPopupMode(QToolButton.MenuButtonPopup)
        evaluate_menu = QMenu(self.evaluate_button)
        evaluate_menu.addAction("评测 ICDAR 2013 官方测试集", self.start_evaluation)
        evaluate_menu.addAction("选择标注文件评测…", self.choose_evaluation_manifest)
        self.evaluate_button.setMenu(evaluate_menu)
        self.evaluate_button.setToolTip("用当前 DET 和 REC 权重评测 ICDAR 2013 官方测试集，右侧菜单可选择标注文件")
        self.evaluate_button.clicked.connect(self.start_evaluation)
        self.actions = (self.open_button, self.run_button, self.copy_button, self.export_button,
                        self.train_button, self.weights_button, self.evaluate_button, self.history_button)
        for button in self.actions[:4]:
            bar.addWidget(button)
        annotation_button = QToolButton()
        annotation_button.setText("标注与查看")
        annotation_button.setPopupMode(QToolButton.MenuButtonPopup)
        annotation_menu = QMenu(annotation_button)
        annotation_menu.addAction("打开标注工作台", self.open_annotations)
        annotation_button.setMenu(annotation_menu)
        annotation_button.clicked.connect(self.open_annotations)
        self.table_annotation = QAction("转为标注草稿", self)
        self.table_annotation.triggered.connect(self.annotate_prediction)
        self.table_annotation.setEnabled(False)
        annotation_menu.addAction(self.table_annotation)
        bar.addWidget(annotation_button)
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
        self.table.addAction(self.table_annotation)
        self.table.setContextMenuPolicy(Qt.ActionsContextMenu)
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
        self.cancel_button = QPushButton("取消评测")
        self.cancel_button.clicked.connect(self.cancel_evaluation)
        self.cancel_button.hide()
        footer.addWidget(self.cancel_button)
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

    def open_annotations(self):
        AnnotationDialog(self, ImagePreview).exec_()

    def annotate_prediction(self):
        if self.path is not None and self.prediction is not None:
            AnnotationDialog(self, ImagePreview, (self.path, self.prediction)).exec_()

    def open_review(self, path):
        result = read_record(path / "review.json")
        if not isinstance(result.get("dataset"), str) or not isinstance(result.get("images"), dict):
            QMessageBox.warning(self, "无法打开错例", "请重新评测以生成逐图错例记录。")
            return
        if "manifest" not in result:
            source = read_record(path / "metrics.json").get("dataset")
            if isinstance(source, str) and Path(source).is_absolute():
                result["manifest"] = source
        ReviewDialog(self, ImagePreview, result, record_path=path).exec_()

    def open_history(self):
        HistoryDialog(self).exec_()

    def open_image(self):
        filename, _ = QFileDialog.getOpenFileName(self, "打开图片", self.preferences.value("last_image_dir", "", type=str), "图片 (*.png *.jpg *.jpeg *.bmp)")
        if filename:
            self.load_image(Path(filename))

    def refresh_weight_status(self):
        summary = []
        for branch, path in self.weights.items():
            label = ("默认 · " if path == default_weight(branch) else "") + f"{path.parent.name} / {path.name}"
            summary.append(f"{branch.upper()}：{label}")
        self.weight_status.setText("  ·  ".join(summary))
        self.weight_status.setToolTip("\n".join(str(path) for path in self.weights.values()))

    def invalidate_prediction(self):
        self.prediction = None
        self.table_annotation.setEnabled(False)
        self.table.setRowCount(0)
        self.preview.show_boxes([])
        self.export_button.setEnabled(False)
        self.copy_button.setEnabled(False)
        self.refresh_weight_status()
        self.status.setText("权重已更新。" + ("可开始识别或运行评测。" if self.path else "可打开图片或运行评测。"))

    def choose_weight(self, branch):
        filename, _ = QFileDialog.getOpenFileName(
            self, f"加载 {branch.upper()} 权重", str(self.weights[branch].parent), "OCR 权重 (*.pth *.kenexs)"
        )
        if not filename:
            return
        self.apply_weight(branch, Path(filename).resolve())

    def apply_weight(self, branch, weight):
        if not valid_weight(weight, branch):
            QMessageBox.warning(self, "无法加载权重", f"请选择 {branch.upper()} 的 .pth 或 .kenexs 文件，并保留旁边的 hyps 配置。")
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
        self.table_annotation.setEnabled(False)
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

    def choose_evaluation_manifest(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择评测标注文件", str(ICDAR), "OCR 标注 (*.txt)")
        if path:
            self.start_evaluation(manifest=Path(path))

    def start_evaluation(self, checked=False, *, manifest=None):
        dataset = manifest.name if manifest else "ICDAR 2013"
        self.evaluation_cancel = Event()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.begin_job("评测", evaluate, message=f"{dataset} · 正在识别测试图片（1 / 2）",
                       cancel=self.evaluation_cancel, progress=self.evaluation_updates, manifest=manifest)

    def cancel_evaluation(self):
        if self.evaluation_cancel is not None:
            self.evaluation_cancel.set()
            self.cancel_button.setEnabled(False)
            self.status.setText("正在取消评测…")

    def begin_job(self, name, function, *args, message, **options):
        for button in self.actions:
            button.setEnabled(False)
        self.busy.setVisible(True)
        self.job_name = name
        self.status.setText(message)
        self.job = self.worker.submit(function, *args, self.weights.copy(), **options)
        self.timer.start()

    def poll(self):
        while True:
            try:
                update = self.evaluation_updates.get_nowait()
            except Empty:
                break
            if self.evaluation_cancel and not self.evaluation_cancel.is_set():
                self.status.setText(update)
        if not self.job.done():
            return
        self.timer.stop()
        self.busy.setVisible(False)
        self.cancel_button.hide()
        self.evaluation_cancel = None
        job, self.job = self.job, None
        for button in self.actions:
            button.setEnabled(True)
        self.run_button.setEnabled(self.path is not None)
        self.export_button.setEnabled(self.prediction is not None)
        self.copy_button.setEnabled(bool(self.prediction and any(self.prediction.get("text", []))))
        try:
            result = job.result()
        except EvaluationCancelled:
            self.status.setText("评测已取消，可以重新运行。")
            return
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
        dataset = Path(metrics.get("dataset", "ICDAR 2013 官方测试集")).name
        self.status.setText(f"{dataset} 评测完成 · DET F1 {det['hmean']:.2%} · REC {rec['accuracy']:.2%}")
        dialog = QDialog(self)
        dialog.setObjectName("evaluationResult")
        dialog.setWindowTitle("OCR 评测结果")
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        summary = QLabel("\n".join((
            f"{dataset}：{metrics['images']} 张图",
            f"检测：精确率 {det['precision']:.2%}，召回率 {det['recall']:.2%}，F1 {det['hmean']:.2%}",
            f"标注框识别：整词准确率（忽略大小写及首尾空白） {rec['accuracy']:.2%}（{rec['exact_matches']} / {rec['words']}）",
            f"整图端到端：F1 {end_to_end['hmean']:.2%}，正确 {metrics['end_to_end_matches']} 个词",
            f"结果目录：{output}",
        )))
        summary.setWordWrap(True)
        summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(summary)
        buttons = QHBoxLayout()
        buttons.addStretch()
        review = QPushButton("查看本次错例")
        review.setEnabled((output / "review.json").is_file())
        review.clicked.connect(dialog.accept)
        buttons.addWidget(review)
        close = QPushButton("关闭")
        close.clicked.connect(dialog.reject)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        dialog.accepted.connect(lambda: self.open_review(output))
        dialog.resize(620, dialog.sizeHint().height())
        dialog.open()

    def show_prediction(self, prediction):
        self.prediction = prediction
        self.table.setRowCount(0)
        texts = zip(prediction.get("text", []), prediction.get("text_score", []))
        for row, (text, score) in enumerate(texts):
            self.table.insertRow(row)
            for column, value in enumerate((str(row + 1), text or "（空）", f"{score:.1%}")):
                self.table.setItem(row, column, QTableWidgetItem(value))
        boxes = prediction.get("box", [])
        self.preview.show_boxes(boxes)
        self.table_annotation.setEnabled(bool(boxes))
        recognized = sum(bool(text.strip()) for text in prediction.get("text", []))
        summary = f"检测到 {len(boxes)} 个文字框 · 成功识别 {recognized} 个" if boxes else "未检测到文字"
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
    if "--check-runtime" in sys.argv:
        import torch
        from kenexs_dl.deepLearning_ocr import infer_ocr

        print(f"OCR runtime ready: {sys.executable}, torch {torch.__version__}, CUDA {torch.cuda.is_available()}")
        print(infer_ocr.__file__)
        sys.exit(0)
    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    application.setStyleSheet((APP_DIR / "style.qss").read_text(encoding="utf-8-sig"))
    application.setFont(QFont("Microsoft YaHei UI", 10))
    window = OcrWindow()
    window.show()
    sys.exit(application.exec_())

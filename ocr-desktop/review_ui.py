"""Read-only image and OCR error comparison for completed evaluations."""
import csv
import json
from hashlib import sha256
from pathlib import Path

from PyQt5.QtCore import QEvent, QRectF, QSignalBlocker, Qt
from PyQt5.QtGui import QImageReader, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
    QPushButton, QShortcut, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from annotation_ui import AnnotationDialog
from label_files import read_labels
from workspace import ICDAR, image_name_key, settings

KINDS = {"miss": "漏检", "false_positive": "误检", "recognition": "文字识别错"}


class ReviewDialog(QDialog):
    def __init__(self, parent, preview_class, result, *, record_path=None):
        super().__init__(parent)
        self.setWindowTitle("评测错例")
        self.resize(1150, 720)
        self.dataset = Path(result["dataset"])
        self.preview_class = preview_class
        official = (ICDAR / "test" / "test.txt").resolve()
        source = result.get("manifest")
        self.manifest = Path(source) if isinstance(source, str) else None
        if self.manifest is None and self.dataset.resolve() == official.parent:
            self.manifest = official
        self.protected_source = official if self.manifest and self.manifest.resolve() == official else None
        self.images = result["images"]
        issues = (issue for path in sorted(self.images, key=lambda path: (image_name_key(path), path))
                  for issue in self.images[path])
        self.issue_ids = {id(issue): f"E{index:04d}" for index, issue in enumerate(issues, 1)}
        self.preferences = settings()
        self.position_key = None
        if record_path is not None:
            record_key = sha256(str(record_path.resolve()).casefold().encode("utf-8")).hexdigest()
            self.position_key = f"evaluation/review/{record_key}"
        self.context = result.get("context") or {}
        self.paths = []
        self.visible = {}
        self.issues = []
        self.displayed_path = None
        self.previews = [preview_class(), preview_class()]
        for source, target in (self.previews, reversed(self.previews)):
            source.view_changed.connect(lambda source=source, target=target: self.sync_preview(source, target))
        self.files = QListWidget()
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["问题", "标注文字", "预测文字", "错例编号"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.installEventFilter(self)
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索图片名或错例编号")
        self.search.setClearButtonEnabled(True)
        self.kind = QComboBox()
        self.kind.addItem("全部错例", None)
        for key, title in KINDS.items():
            self.kind.addItem(title, key)
        fit = QPushButton("适应窗口")
        fit.clicked.connect(self.fit_previews)
        self.link_views = QCheckBox("联动视图")
        self.link_views.setChecked(True)
        self.link_views.toggled.connect(self.sync_left_to_right)
        self.show_context = QCheckBox("显示整图框")
        self.show_context.setEnabled(bool(self.context))
        if not self.context:
            self.show_context.setToolTip("重新评测可生成整图框数据")
        self.show_context.toggled.connect(self.redraw_current_issue)
        self.order = QComboBox()
        self.order.addItem("按文件名", "name")
        self.order.addItem("按错例数降序", "count")
        self.first_image = QPushButton("跳到首项")
        self.first_image.clicked.connect(self.jump_to_first)
        for widget in (self.search, self.kind, self.order, self.first_image,
                       self.link_views, self.show_context, fit):
            toolbar.addWidget(widget)
        layout.addLayout(toolbar)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        content = QSplitter()
        content.addWidget(self.files)
        for label, preview in zip(("标注框", "预测框"), self.previews):
            panel = QWidget()
            column = QVBoxLayout(panel)
            column.addWidget(QLabel(label))
            column.addWidget(preview)
            content.addWidget(panel)
        content.setSizes([200, 470, 470])
        layout.addWidget(content, 1)
        layout.addWidget(self.table)
        navigation = QHBoxLayout()
        self.issue_position = QLabel()
        self.previous_issue = QPushButton("上一条")
        self.next_issue = QPushButton("下一条")
        for button, delta, shortcut in (
            (self.previous_issue, -1, "Alt+Up"), (self.next_issue, 1, "Alt+Down")
        ):
            button.clicked.connect(lambda _, delta=delta: self.move_issue(delta))
            button.setToolTip(shortcut)
            QShortcut(QKeySequence(shortcut), self, activated=lambda delta=delta: self.move_issue(delta))
        self.open_annotation_button = QPushButton("在标注中打开此图")
        self.open_annotation_button.clicked.connect(self.open_annotation)
        self.export_button = QPushButton()
        self.export_button.setToolTip("将当前筛选的错例导出到 CSV")
        self.export_button.clicked.connect(self.export_filtered)
        if self.manifest is None:
            self.open_annotation_button.setToolTip("这条评测记录没有保存标注清单位置")
        navigation.addWidget(self.issue_position, 1)
        navigation.addWidget(self.export_button)
        navigation.addWidget(self.open_annotation_button)
        navigation.addWidget(self.previous_issue)
        navigation.addWidget(self.next_issue)
        layout.addLayout(navigation)
        self.files.currentRowChanged.connect(self.show_image)
        self.table.currentCellChanged.connect(self.show_issue)
        self.search.textChanged.connect(self.filter_images)
        self.kind.currentIndexChanged.connect(self.filter_images)
        self.order.currentIndexChanged.connect(self.filter_images)
        self.finished.connect(self.remember_position)
        self.restore_position()

    def remember_position(self):
        if self.position_key is None:
            return
        row = self.table.currentRow()
        self.preferences.setValue(self.position_key, {
            "search": self.search.text(),
            "kind": self.kind.currentData() or "",
            "order": self.order.currentData(),
            "image": self.displayed_path or "",
            "issue": self.issue_ids[id(self.issues[row])] if 0 <= row < len(self.issues) else "",
        })

    def restore_position(self):
        state = self.preferences.value(self.position_key, {}, type=dict) if self.position_key else {}
        with QSignalBlocker(self.search), QSignalBlocker(self.kind), QSignalBlocker(self.order):
            self.search.setText(state.get("search", ""))
            self.kind.setCurrentIndex(max(0, self.kind.findData(state.get("kind") or None)))
            self.order.setCurrentIndex(max(0, self.order.findData(state.get("order", "name"))))
        self.filter_images()
        image = state.get("image")
        if image in self.visible:
            self.files.setCurrentRow(self.paths.index(image))
            self.files.scrollToItem(self.files.currentItem())
            for row, issue in enumerate(self.issues):
                if self.issue_ids[id(issue)] == state.get("issue"):
                    self.table.selectRow(row)
                    self.table.scrollToItem(self.table.item(row, 0))
                    break

    def sync_left_to_right(self):
        self.sync_preview(*self.previews)

    def sync_preview(self, source, target):
        if not (self.link_views.isChecked() and source.has_image and target.has_image):
            return
        with QSignalBlocker(target):
            if source.zoom_steps:
                target.zoom_steps = source.zoom_steps
                target.setTransform(source.transform())
                target.centerOn(source.mapToScene(source.viewport().rect().center()))
            elif target.zoom_steps:
                target.fit_image()

    def fit_previews(self):
        for preview in self.previews:
            preview.fit_image()

    def filter_images(self):
        current = self.files.currentRow()
        previous = self.paths[current] if current >= 0 else None
        query = self.search.text().strip().casefold()
        kind = self.kind.currentData()
        self.visible = {}
        by_id = query.startswith("e") and query[1:].isdigit()
        for path, issues in self.images.items():
            if not by_id and query not in Path(path).name.casefold():
                continue
            matching = [
                issue for issue in issues
                if (kind is None or issue["kind"] == kind)
                and (not by_id or self.issue_ids[id(issue)].casefold() == query)
            ]
            if matching:
                self.visible[path] = matching
        if self.order.currentData() == "count":
            self.paths = sorted(self.visible, key=lambda path: (-len(self.visible[path]), image_name_key(path)))
        else:
            self.paths = sorted(self.visible, key=image_name_key)
        self.filtered_count = sum(len(issues) for issues in self.visible.values())
        self.first_image.setEnabled(bool(self.paths))
        self.export_button.setEnabled(bool(self.filtered_count))
        self.export_button.setText(f"导出 {self.filtered_count} 条")
        self.files.blockSignals(True)
        self.files.clear()
        for path in self.paths:
            self.files.addItem(f"{Path(path).name} · {len(self.visible[path])} 条")
            self.files.item(self.files.count() - 1).setToolTip(path)
        index = (self.paths.index(previous) if previous in self.visible else 0 if self.paths else -1)
        self.files.setCurrentRow(index)
        self.files.blockSignals(False)
        self.show_image(index)

    def jump_to_first(self):
        if not self.paths:
            return
        self.files.setCurrentRow(0)
        self.files.scrollToTop()
        self.table.selectRow(0)
        self.table.scrollToTop()

    def open_annotation(self):
        if self.manifest is None or self.displayed_path is None:
            return
        image = (self.dataset / self.displayed_path).resolve()
        try:
            labels = read_labels(self.manifest)
            if image not in labels:
                raise ValueError(f"当前标注清单中没有这张图片：{image}")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "无法打开标注", str(error))
            return
        dialog = AnnotationDialog(self, self.preview_class, protected_source=self.protected_source)
        dialog.load(labels, self.manifest.parent, self.manifest)
        row = self.table.currentRow()
        issue = self.issues[row] if 0 <= row < len(self.issues) else {}
        dialog.focus_issue(image, self.issue_ids.get(id(issue)), issue)
        if self.protected_source is not None:
            dialog.setWindowTitle("OCR 标注与查看 · 官方测试标注，修改请另存")
        dialog.exec_()

    def export_filtered(self):
        if not self.filtered_count:
            return
        count = self.filtered_count
        path, _ = QFileDialog.getSaveFileName(self, f"导出当前筛选的 {count} 条错例", "OCR错例.csv", "CSV (*.csv)")
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".csv")
        try:
            with target.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("原图路径", "错例类型", "标注文字", "预测文字", "错例编号",
                                 "标注框坐标", "预测框坐标"))
                for image in self.paths:
                    for issue in self.visible[image]:
                        label = issue.get("label") or {}
                        prediction = issue.get("prediction") or {}
                        writer.writerow((image, KINDS[issue["kind"]], label.get("transcription", ""),
                                         prediction.get("text", ""), self.issue_ids[id(issue)],
                                         json.dumps(label["points"]) if "points" in label else "",
                                         json.dumps(prediction["points"]) if "points" in prediction else ""))
        except OSError as error:
            QMessageBox.warning(self, "无法导出错例", str(error))
            return
        QMessageBox.information(self, "错例已导出", f"已导出 {count} 条错例。\n{target}")

    def eventFilter(self, widget, event):
        if (widget is self.table and event.type() == QEvent.KeyPress
                and event.modifiers() == Qt.NoModifier and self.issues):
            if event.key() == Qt.Key_Up and self.table.currentRow() == 0:
                self.move_issue(-1)
                return True
            if event.key() == Qt.Key_Down and self.table.currentRow() == len(self.issues) - 1:
                self.move_issue(1)
                return True
        return super().eventFilter(widget, event)

    def move_issue(self, delta):
        if not self.issues:
            return
        row = self.table.currentRow() + delta
        if 0 <= row < len(self.issues):
            self.table.selectRow(row)
            self.table.scrollToItem(self.table.item(row, 0))
            return
        index = self.files.currentRow() + delta
        if 0 <= index < len(self.paths):
            with QSignalBlocker(self.files):
                self.files.setCurrentRow(index)
            self.files.scrollToItem(self.files.currentItem())
            self.show_image(index, select_last=delta < 0)

    def update_navigation(self, row):
        image = self.files.currentRow()
        self.issue_position.setText(f"当前图片第 {row + 1} / {len(self.issues)} 条" if row >= 0 else "")
        self.open_annotation_button.setEnabled(row >= 0 and self.manifest is not None)
        self.previous_issue.setEnabled(row >= 0 and (row > 0 or image > 0))
        self.next_issue.setEnabled(row >= 0 and (row + 1 < len(self.issues) or image + 1 < len(self.paths)))

    def show_image(self, index, *, select_last=False):
        if index < 0:
            self.displayed_path = None
            self.issues = []
            self.table.setRowCount(0)
            for preview in self.previews:
                preview.clear_image("")
            self.summary.setText("没有匹配的错例。" if self.images else "没有错例。")
            self.update_navigation(-1)
            return
        path = self.paths[index]
        preserve_view = self.displayed_path == path and all(p.has_image for p in self.previews)
        old_row = self.table.currentRow()
        old_issue = self.issues[old_row] if preserve_view and 0 <= old_row < len(self.issues) else None
        self.displayed_path = path
        self.summary.setText(f"{index + 1} / {len(self.paths)} 张匹配 · {path}")
        if not preserve_view:
            reader = QImageReader(str(self.dataset / path))
            reader.setAutoTransform(True)
            picture = reader.read()
            if picture.isNull():
                self.summary.setText(f"无法读取图片：{path} · {reader.errorString()}")
                for preview in self.previews:
                    preview.clear_image("无法读取图片")
            else:
                pixmap = QPixmap.fromImage(picture)
                for preview in self.previews:
                    with QSignalBlocker(preview):
                        preview.show_image(pixmap)
        self.issues = self.visible[path]
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(self.issues))
            for row, issue in enumerate(self.issues):
                label = issue.get("label")
                prediction = issue.get("prediction")
                for column, value in enumerate((KINDS[issue["kind"]],
                                                label["transcription"] if label else "—",
                                                prediction["text"] or "（空）" if prediction else "—",
                                                self.issue_ids[id(issue)])):
                    self.table.setItem(row, column, QTableWidgetItem(value))
            selected = len(self.issues) - 1 if select_last else 0
            if old_issue is not None:
                selected = next((row for row, issue in enumerate(self.issues) if issue is old_issue), selected)
            self.table.selectRow(selected)
            self.table.scrollToItem(self.table.item(selected, 0))
        self.show_issue(selected, reveal=not preserve_view)

    def redraw_current_issue(self):
        self.show_issue(self.table.currentRow(), reveal=False)

    def show_issue(self, row, *_, reveal=True):
        self.update_navigation(row if 0 <= row < len(self.issues) else -1)
        if not 0 <= row < len(self.issues):
            return
        issue = self.issues[row]
        context = self.context.get(self.displayed_path, {}) if self.show_context.isChecked() else {}
        area = QRectF()
        for preview, key in zip(self.previews, ("label", "prediction")):
            if not preview.has_image:
                continue
            coordinates = list(context.get(key, []))
            box = issue.get(key)
            selected = -1
            if box:
                points = box["points"]
                if points not in coordinates:
                    coordinates.append(points)
                selected = coordinates.index(points)
            preview.show_boxes(coordinates)
            preview.highlight(selected)
            if context:
                for index, (outline, number) in enumerate(preview.boxes):
                    opacity = 1 if index == selected else 0.30
                    outline.setOpacity(opacity)
                    number.setOpacity(opacity)
            if reveal and selected >= 0:
                if self.link_views.isChecked():
                    area = area.united(preview.boxes[selected][0].sceneBoundingRect())
                else:
                    preview.reveal_box(selected)
        if reveal and not area.isEmpty() and self.previews[0].has_image:
            self.previews[0].ensureVisible(area, 12, 12)
            self.sync_left_to_right()

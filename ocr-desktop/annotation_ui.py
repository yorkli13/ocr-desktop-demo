"""Browse and edit OCR image annotations in image-pixel coordinates."""
from hashlib import sha256
from pathlib import Path

from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QColor, QImageReader, QKeySequence, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
    QPushButton, QShortcut, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from label_files import read_labels, write_labels
from workspace import ICDAR, IMAGE_EXTENSIONS, image_name_key, settings


def valid_quadrilateral(points):
    edges = zip(points, points[1:] + points[:1], points[2:] + points[:2])
    turns = [(b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
             for a, b, c in edges]
    return all(turn > 0 for turn in turns) or all(turn < 0 for turn in turns)


class AnnotationDialog(QDialog):
    def __init__(self, parent, preview_class, draft=None, *, protected_source=None):
        super().__init__(parent)
        self.setWindowTitle("OCR 标注与查看")
        self.resize(1100, 680)
        self.images = {}
        self.paths = []
        self.visible_paths = []
        self.reviewed = set()
        self.saved_reviewed = set()
        self.edited_images = set()
        self.target = self.current = self.session_manifest = None
        self.preferences = settings()
        self.protected_source = protected_source
        self.dirty = False
        self.drawing = False
        self.vertices = []
        self.markers = []
        self.handles = []
        self.drag_vertex = None
        self.preview = preview_class()
        self.preview.viewport().installEventFilter(self)
        self.files = QListWidget()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索图片名")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter_images)
        self.review_filter = QComboBox()
        for title, state in (("全部图片", "all"), ("待检查", "pending"), ("已检查", "reviewed")):
            self.review_filter.addItem(title, state)
        self.review_filter.currentIndexChanged.connect(self.filter_images)
        self.review_progress = QLabel()
        self.mark_review = QPushButton("标为已检查")
        self.mark_review.setEnabled(False)
        self.mark_review.clicked.connect(self.toggle_review_status)
        self.files.currentRowChanged.connect(self.show_image)
        self.table = QTableWidget(0, 1)
        self.table.setHorizontalHeaderLabels(["标注文字"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.currentCellChanged.connect(self.highlight_selection)
        self.table.itemChanged.connect(self.edit_text)
        self.status = QLabel("打开图片目录或标注文件开始。")
        self.draw = QPushButton("新增四点框")
        self.draw.setCheckable(True)
        self.draw.toggled.connect(self.toggle_drawing)
        self.delete = QPushButton("删除选中框")
        self.delete.clicked.connect(self.delete_box)
        self.draw.setEnabled(False)
        self.delete.setEnabled(False)

        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        for label, action in (
            ("打开图片目录", self.open_folder), ("打开标注文件", self.open_labels),
            ("保存标注", self.save), ("另存为", lambda: self.save_as()),
        ):
            button = QPushButton(label)
            button.clicked.connect(action)
            toolbar.addWidget(button)
        if draft:
            self.import_draft(*draft)
        toolbar.addStretch()
        fit = QPushButton("适应窗口")
        fit.clicked.connect(self.preview.fit_image)
        toolbar.addWidget(fit)
        toolbar.addWidget(self.draw)
        toolbar.addWidget(self.delete)
        layout.addLayout(toolbar)
        splitter = QSplitter()
        image_list = QWidget()
        navigation = QVBoxLayout(image_list)
        navigation.setContentsMargins(0, 0, 0, 0)
        navigation.addWidget(self.search)
        navigation.addWidget(self.review_filter)
        navigation.addWidget(self.review_progress)
        navigation.addWidget(self.files)
        navigation.addWidget(self.mark_review)
        for widget in (image_list, self.preview, self.table):
            splitter.addWidget(widget)
        splitter.setSizes([200, 620, 250])
        layout.addWidget(splitter, 1)
        layout.addWidget(self.status)
        QShortcut(QKeySequence.Save, self, activated=self.save)

    def import_draft(self, image, prediction):
        rows = [{"points": [list(point) for point in box], "transcription": text}
                for box, text in zip(prediction.get("box", []), prediction.get("text", []))]
        self.load({image.resolve(): rows}, image.resolve().parent)
        self.dirty = True

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "打开图片目录", str(ICDAR))
        if folder and self.confirm_replace():
            root = Path(folder)
            images = {path.resolve(): [] for path in sorted(root.rglob("*"))
                      if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}
            self.load(images, root)

    def open_labels(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开 OCR 标注文件", str(ICDAR), "OCR 标注 (*.txt)")
        if not path or not self.confirm_replace():
            return
        source = Path(path)
        try:
            images = read_labels(source)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "打开失败", str(error))
            return
        self.load(images, source.parent, source)

    def load(self, images, root, source=None):
        if not images:
            QMessageBox.information(self, "没有可查看的图片", "请选择包含图片的目录或非空标注文件。")
            return
        self.remember_position()
        self.session_manifest = source
        self.images = images
        self.paths = sorted(images, key=image_name_key)
        self.reviewed = set()
        if self.session_manifest is not None:
            checked = self.preferences.value(f"{self.position_key()}/reviewed", [], type=list)
            self.reviewed = {Path(path) for path in checked} & self.images.keys()
        self.saved_reviewed = self.reviewed.copy()
        self.edited_images.clear()
        self.target = None
        self.root = root
        self.dirty = False
        self.current = None
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.review_filter.blockSignals(True)
        self.review_filter.setCurrentIndex(0)
        self.review_filter.blockSignals(False)
        self.filter_images()
        self.restore_position()

    def focus_image(self, image):
        if image in self.visible_paths:
            self.files.setCurrentRow(self.visible_paths.index(image))
            self.files.scrollToItem(self.files.currentItem())

    def focus_issue(self, image, issue_id, issue):
        self.focus_image(image)
        if self.current != image or not self.preview.has_image or not issue_id:
            return
        label = (issue.get("label") or {}).get("points")
        prediction = (issue.get("prediction") or {}).get("points")
        row = next((index for index, entry in enumerate(self.images[image])
                    if entry["points"] == label), -1)
        if row >= 0:
            self.table.selectRow(row)
            self.table.scrollToItem(self.table.item(row, 0))

        points = prediction if prediction != label else None
        if not points and row < 0:
            points = label
        if points:
            pen = QPen(QColor("#fbbf24"), 3, Qt.DashLine)
            pen.setCosmetic(True)
            outline = self.preview.scene().addPolygon(QPolygonF([QPointF(x, y) for x, y in points]), pen)
            outline.setZValue(3)
            outline.setToolTip(f"{issue_id} 错例位置")
            self.preview.ensureVisible(outline, 12, 12)
        self.status.setText(f"{image.name} · 已定位错例 {issue_id}")

    def position_key(self):
        absolute = str(self.session_manifest.resolve()).casefold()
        return f"annotation/position/{sha256(absolute.encode('utf-8')).hexdigest()}"

    def remember_position(self):
        if self.session_manifest is None or self.current is None:
            return
        key = self.position_key()
        self.preferences.setValue(f"{key}/image", str(self.current))
        self.preferences.setValue(f"{key}/box", self.table.currentRow())

    def restore_position(self):
        if self.session_manifest is None:
            return
        key = self.position_key()
        path = Path(self.preferences.value(f"{key}/image", "", type=str))
        if path not in self.images:
            return
        self.focus_image(path)
        row = self.preferences.value(f"{key}/box", -1, type=int)
        if 0 <= row < self.table.rowCount():
            self.table.selectRow(row)
            self.table.scrollToItem(self.table.item(row, 0))

    def remember_reviewed(self):
        if self.session_manifest is not None:
            self.preferences.setValue(f"{self.position_key()}/reviewed",
                                      sorted(map(str, self.saved_reviewed)))

    def toggle_review_status(self):
        if self.current is None:
            return
        if self.current in self.reviewed:
            self.reviewed.remove(self.current)
        else:
            self.reviewed.add(self.current)
        if self.current not in self.edited_images:
            if self.current in self.reviewed:
                self.saved_reviewed.add(self.current)
            else:
                self.saved_reviewed.discard(self.current)
            self.remember_reviewed()
        self.filter_images(fallback=self.files.currentRow())

    def update_review_controls(self):
        self.review_progress.setText(f"已检查 {len(self.reviewed)} / {len(self.paths)} 张")
        self.mark_review.setEnabled(self.preview.has_image and self.current is not None)
        self.mark_review.setText("标为待检查" if self.current in self.reviewed else "标为已检查")

    def filter_images(self, *_, fallback=0):
        previous = self.current
        query = self.search.text().strip().casefold()
        state = self.review_filter.currentData()
        self.visible_paths = [path for path in self.paths
                              if query in path.name.casefold()
                              and (state == "all" or (path in self.reviewed) == (state == "reviewed"))]
        if not self.visible_paths:
            self.remember_position()
        self.files.blockSignals(True)
        self.files.clear()
        for image in self.visible_paths:
            item_path = image.relative_to(self.root) if image.is_relative_to(self.root) else image
            suffix = " · 已检查" if image in self.reviewed else ""
            self.files.addItem(f"{item_path}{suffix}")
            self.files.item(self.files.count() - 1).setToolTip(str(item_path))
        index = (self.visible_paths.index(previous) if previous in self.visible_paths
                 else min(fallback, len(self.visible_paths) - 1))
        self.files.setCurrentRow(index)
        self.files.blockSignals(False)
        if index < 0 or self.visible_paths[index] != previous or not self.preview.has_image:
            self.show_image(index)
        else:
            self.update_image_status()
            self.update_review_controls()

    def update_image_status(self):
        self.status.setText(f"{self.files.currentRow() + 1} / {len(self.visible_paths)} · "
                            f"共 {len(self.paths)} 张 · {self.current.name}")

    def show_image(self, index):
        self.draw.setChecked(False)
        self.clear_handles()
        self.current = self.visible_paths[index] if index >= 0 else None
        if self.current is None:
            self.preview.clear_image("没有匹配的图片")
            self.table.setRowCount(0)
            self.draw.setEnabled(False)
            self.delete.setEnabled(False)
            self.status.setText(f"0 张匹配 · 共 {len(self.paths)} 张")
            self.update_review_controls()
            return
        reader = QImageReader(str(self.current))
        reader.setAutoTransform(True)
        picture = reader.read()
        if picture.isNull():
            self.preview.clear_image("无法读取图片")
            self.status.setText(f"{self.current} · {reader.errorString()}")
        else:
            self.preview.show_image(QPixmap.fromImage(picture))
            self.update_image_status()
        self.draw.setEnabled(not picture.isNull())
        self.refresh_rows()
        self.update_review_controls()

    def refresh_rows(self, selected=-1):
        labels = self.images[self.current]
        self.table.blockSignals(True)
        self.table.setRowCount(len(labels))
        for index, row in enumerate(labels):
            self.table.setItem(index, 0, QTableWidgetItem(row["transcription"]))
        self.table.setCurrentCell(selected, 0)
        self.table.blockSignals(False)
        if self.preview.has_image:
            self.preview.show_boxes([row["points"] for row in labels])
            self.highlight_selection(selected)
        self.delete.setEnabled(bool(labels))

    def clear_handles(self):
        for marker in self.handles:
            self.preview.scene().removeItem(marker)
        self.handles.clear()
        self.drag_vertex = None

    def highlight_selection(self, row, *_):
        self.clear_handles()
        self.preview.highlight(row)
        if self.drawing or self.current is None or not self.preview.has_image or row < 0:
            return
        self.preview.reveal_box(row)
        points = self.images[self.current][row]["points"]
        if len(points) != 4:
            return
        for x, y in points:
            handle = self.preview.scene().addRect(-4, -4, 8, 8, QPen(QColor("#142639")))
            handle.setBrush(QColor("#fbbf24"))
            handle.setFlag(handle.ItemIgnoresTransformations)
            handle.setPos(x, y)
            self.handles.append(handle)
        self.preview.setToolTip("Ctrl+滚轮缩放，按住鼠标中键拖动，拖动黄色顶点调整框")

    def annotation_changed(self):
        self.dirty = True
        self.edited_images.add(self.current)
        if self.current not in self.reviewed:
            return
        self.reviewed.remove(self.current)
        if self.review_filter.currentData() == "reviewed":
            # Keep the active image visible while its review state changes.
            self.review_filter.setCurrentIndex(0)
        else:
            self.filter_images()

    def edit_text(self, item):
        label = self.images[self.current][item.row()]
        if label["transcription"] != item.text():
            label["transcription"] = item.text()
            self.annotation_changed()

    def delete_box(self):
        row = self.table.currentRow()
        if row >= 0:
            del self.images[self.current][row]
            self.annotation_changed()
            self.refresh_rows(min(row, len(self.images[self.current]) - 1))

    def toggle_drawing(self, active):
        self.drawing = active
        self.vertices.clear()
        for marker in self.markers:
            self.preview.scene().removeItem(marker)
        self.markers.clear()
        self.preview.viewport().setCursor(Qt.CrossCursor if active else Qt.ArrowCursor)
        if active:
            self.clear_handles()
            self.status.setText("沿文字边缘依次点击四个角，取消时再次点击「新增四点框」。")
        elif self.current:
            self.highlight_selection(self.table.currentRow())
            self.update_image_status()

    def eventFilter(self, widget, event):
        if widget is self.preview.viewport() and self.drag_vertex is not None:
            if event.type() == QEvent.MouseMove:
                self.handles[self.drag_vertex].setPos(self.preview.mapToScene(event.pos()))
                return True
            if event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                self.move_vertex(self.preview.mapToScene(event.pos()))
                return True
        if (widget is self.preview.viewport() and event.type() == QEvent.MouseButtonPress
                and event.button() == Qt.LeftButton and self.preview.has_image):
            point = self.preview.mapToScene(event.pos())
            if self.drawing and self.preview.sceneRect().contains(point):
                self.add_vertex(point)
                return True
            if self.drawing:
                return True
            for index, handle in enumerate(self.handles):
                offset = self.preview.mapFromScene(handle.pos()) - event.pos()
                if offset.manhattanLength() <= 9:
                    self.drag_vertex = index
                    return True
            for index in reversed(range(len(self.preview.boxes))):
                outline, _ = self.preview.boxes[index]
                if outline.polygon().containsPoint(point, Qt.OddEvenFill):
                    self.table.setCurrentCell(index, 0)
                    return True
        return super().eventFilter(widget, event)

    def move_vertex(self, point):
        row = self.table.currentRow()
        entry = self.images[self.current][row]
        points = entry["points"].copy()
        points[self.drag_vertex] = [round(point.x()), round(point.y())]
        if self.preview.sceneRect().contains(point) and valid_quadrilateral(points):
            if points != entry["points"]:
                entry["points"] = points
                self.annotation_changed()
        else:
            self.status.setText("请将顶点拖到图像内，并保持四点框边缘不交叉。")
        self.refresh_rows(row)

    def add_vertex(self, point):
        self.vertices.append([round(point.x()), round(point.y())])
        size = 4 / self.preview.transform().m11()
        pen = QPen(QColor("#fbbf24"))
        pen.setCosmetic(True)
        self.markers.append(self.preview.scene().addEllipse(point.x() - size, point.y() - size,
                                                            size * 2, size * 2, pen))
        if len(self.vertices) == 4:
            points = self.vertices.copy()
            self.draw.setChecked(False)
            if not valid_quadrilateral(points):
                self.status.setText("四个角需要沿边缘依次点击。请重新新增四点框。")
                return
            rows = self.images[self.current]
            rows.append({"points": points, "transcription": ""})
            self.annotation_changed()
            self.refresh_rows(len(rows) - 1)
            self.table.editItem(self.table.item(len(rows) - 1, 0))

    def save_as(self):
        if not self.images:
            return False
        name, _ = QFileDialog.getSaveFileName(self, "保存 OCR 标注", str(self.root / "annotations.txt"),
                                               "OCR 标注 (*.txt)")
        if not name:
            return False
        return self.save_to(Path(name))

    def save(self):
        return self.save_to(self.target) if self.target else self.save_as()

    def commit_text_edit(self):
        editor = self.focusWidget()
        if isinstance(editor, QLineEdit) and self.table.isAncestorOf(editor):
            self.table.commitData(editor)

    def save_to(self, target):
        if self.protected_source is not None and target.resolve() == self.protected_source:
            QMessageBox.warning(self, "请另存标注", "当前标注来自官方测试集，请选择其他文件保存副本。")
            return False
        self.commit_text_edit()
        try:
            write_labels(target, self.images)
        except OSError as error:
            QMessageBox.warning(self, "保存失败", str(error))
            return False
        self.remember_position()
        self.target = self.session_manifest = target
        self.remember_position()
        self.saved_reviewed = self.reviewed.copy()
        self.remember_reviewed()
        self.edited_images.clear()
        self.dirty = False
        self.status.setText(f"已保存到 {target}")
        return True

    def confirm_replace(self):
        self.commit_text_edit()
        if not self.dirty:
            return True
        choice = QMessageBox.question(self, "标注尚未保存", "要保存当前标注的修改吗？",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                                      QMessageBox.Save)
        return choice == QMessageBox.Discard or (choice == QMessageBox.Save and self.save())

    def reject(self):
        if self.confirm_replace():
            self.remember_position()
            super().reject()

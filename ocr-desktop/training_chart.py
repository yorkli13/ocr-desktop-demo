"""Plot the epoch summaries emitted by the OCR trainer."""
import math
import re

from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget


class Curve(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(132)
        self.points = {}
        self.percentage = False

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        area = self.rect().adjusted(54, 8, -20, -24)
        foreground = self.palette().text().color()
        painter.setPen(foreground)
        if not self.points:
            painter.drawText(self.rect(), Qt.AlignCenter, "等待指标")
            return
        last = max(2, max(self.points))
        top = 1.0 if self.percentage else max(0.001, max(self.points.values()))
        for fraction in (0, 0.5, 1):
            y = int(area.bottom() - area.height() * fraction)
            grid = QColor(foreground)
            grid.setAlpha(55)
            painter.setPen(grid)
            painter.drawLine(area.left(), y, area.right(), y)
            painter.setPen(foreground)
            value = top * fraction
            label = f"{value:.0%}" if self.percentage else f"{value:.3g}"
            painter.drawText(4, y + 4, label)
        painter.drawText(area.left(), self.height() - 3, "1")
        painter.drawText(area.right() - 45, self.height() - 3, f"{last} 轮")
        painter.setPen(QPen(QColor("#3977c5"), 2))
        points = QPolygonF([
            QPointF(area.left() + area.width() * (epoch - 1) / (last - 1),
                    area.bottom() - area.height() * value / top)
            for epoch, value in sorted(self.points.items())
        ])
        painter.drawPolyline(points)
        if len(points) == 1:
            painter.drawEllipse(points[0], 3, 3)


class TrainingChart(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        layout.addWidget(QLabel("训练损失（每轮最后一次记录）"))
        self.loss = Curve()
        layout.addWidget(self.loss)
        layout.addWidget(QLabel("验证指标"))
        self.validation = Curve()
        self.validation.percentage = True
        layout.addWidget(self.validation)
        self.reset("")

    def reset(self, branch):
        self.metric = "hmean" if branch == "det" else "acc"
        self.metric_label = "检测 F1" if branch == "det" else "整词准确率"
        self.epoch = self.total = 0
        self.best_epoch = None
        self.loss.points.clear()
        self.validation.points.clear()
        self.refresh()

    def consume(self, lines):
        changed = False
        for line in lines:
            epoch = re.search(r"epoch:\s*\[(\d+)/(\d+)\]", line)
            if epoch:
                self.epoch, self.total = map(int, epoch.groups())
                loss = re.search(r"(?<![\w])loss:\s*([\d.eE+-]+)", line)
                if loss:
                    value = float(loss[1])
                    if math.isfinite(value):
                        self.loss.points[self.epoch] = value
                changed = True
            if "cur metric," in line and self.epoch:
                metric = re.search(rf"\b{self.metric}:\s*([\d.]+)", line)
                if metric:
                    self.validation.points[self.epoch] = float(metric[1])
                    changed = True
            if "best metric," in line:
                best = re.search(r"best_epoch:\s*(\d+)", line)
                if best:
                    self.best_epoch = int(best[1])
                    changed = True
        if changed:
            self.refresh()

    def refresh(self):
        message = f"训练进度 · {self.epoch} / {self.total} 轮" if self.total else "等待训练日志"
        points = self.validation.points
        if points:
            latest = points[max(points)]
            best_epoch = self.best_epoch if self.best_epoch in points else max(points, key=points.get)
            message += (f"  ·  最新{self.metric_label} {latest:.2%}"
                        f"  ·  最佳 {points[best_epoch]:.2%}（第 {best_epoch} 轮）")
        self.summary.setText(message)
        self.loss.update()
        self.validation.update()

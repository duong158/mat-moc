"""Matmoc production desktop application built with PySide6 (SCRFD + ArcFace 512d)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sqlite3
import sys
from time import monotonic

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRect, QRectF, QTimer, Qt
from PySide6.QtGui import (
    QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from auth import AdminAuth, AdminAuthError
from face_mesh import load_photo
from gallery import MATCH_THRESHOLD, MAX_BATCH, FaceDirectory, read_photo_path


BACKGROUND = "#F4F6F5"
SURFACE = "#FFFFFF"
STAGE_BG = "#0E1412"
INK = "#142621"
MUTED = "#596D66"
ACCENT = "#0F766E"
ACCENT_SOFT = "#E6F4F1"
ACCENT_HOVER = "#0B5E58"
BORDER = "#DCE4E0"
ERROR = "#C0392B"
IMAGE_FILTER = "Ảnh (*.png *.jpg *.jpeg *.webp *.bmp *.pgm);;Tất cả tệp (*.*)"
VIDEO_FILTER = "Video (*.mp4 *.avi *.mov *.mkv);;Tất cả tệp (*.*)"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

STYLESHEET = f"""
QWidget {{
    background-color: {BACKGROUND};
    color: {INK};
    font-family: "Segoe UI";
    font-size: 13px;
}}
QLabel {{
    background: transparent;
}}
QFrame#Card {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QFrame#PersonCard {{
    background-color: #F8FAF9;
    border: 1px solid #E2EAE6;
    border-radius: 10px;
}}
QFrame#MediaBar {{
    background-color: #F6F9F8;
    border: 1px solid #E2EAE6;
    border-radius: 9px;
}}
QLabel#Badge {{
    background-color: {ACCENT_SOFT};
    color: {ACCENT};
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 700;
}}
QLabel#TelemetryPill {{
    background-color: #EEF3F1;
    color: {INK};
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton {{
    background-color: {SURFACE};
    color: {INK};
    border: 1px solid #C6D3CD;
    border-radius: 8px;
    padding: 6px 13px;
    font-size: 12.5px;
    font-weight: 500;
}}
QPushButton:hover:!disabled {{
    background-color: #ECF2EF;
    border-color: #A8BCB3;
}}
QPushButton:focus {{
    border-color: {ACCENT};
}}
QPushButton:disabled {{
    color: #95A6A0;
    background-color: #F7F9F8;
    border-color: #E2E8E5;
}}
QPushButton#PrimaryButton {{
    background-color: {ACCENT};
    color: #FFFFFF;
    border-color: {ACCENT};
    font-weight: 600;
}}
QPushButton#PrimaryButton:hover:!disabled {{
    background-color: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}
QPushButton#PrimaryButton:disabled {{
    background-color: #8FBDB8;
    border-color: #8FBDB8;
    color: #F2F6F4;
}}
QPushButton#DangerButton {{
    background-color: #FDF2F2;
    color: {ERROR};
    border-color: #EBC2BE;
    font-weight: 600;
}}
QPushButton#DangerButton:hover:!disabled {{
    background-color: {ERROR};
    color: #FFFFFF;
    border-color: {ERROR};
}}
QPushButton#NavTab {{
    background-color: transparent;
    color: {MUTED};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#NavTab:hover:!checked {{
    background-color: #E7EFEA;
    color: {INK};
}}
QPushButton#NavTab:checked {{
    background-color: {SURFACE};
    color: {ACCENT};
    border: 1px solid {BORDER};
}}
QPushButton#GhostChip {{
    background-color: #F4F7F6;
    border: 1px solid #D5E0DB;
    padding: 4px 10px;
    font-size: 11.5px;
    border-radius: 6px;
}}
QPushButton#GhostChip:hover:!disabled {{
    background-color: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: {ACCENT};
}}
QLineEdit, QComboBox, QDoubleSpinBox {{
    background-color: {SURFACE};
    color: {INK};
    border: 1px solid #C6D3CD;
    border-radius: 8px;
    padding: 5px 9px;
    font-size: 12.5px;
}}
QDoubleSpinBox {{
    padding: 3px 6px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
}}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT};
}}
QListWidget {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 4px;
}}
QCheckBox {{
    spacing: 6px;
    color: {INK};
    font-size: 12px;
    font-weight: 600;
    background: transparent;
}}
QProgressBar {{
    background-color: #E2EAE6;
    border: none;
    border-radius: 3px;
    max-height: 6px;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 3px;
}}
QSlider::groove:horizontal {{
    height: 5px;
    background: #DCE4E0;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {ACCENT};
    border: 2px solid #FFFFFF;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {ACCENT_HOVER};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: #CBD6D1;
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #A4B6AF;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 0 2px;
}}
QScrollBar::handle:horizontal {{
    background: #CBD6D1;
    border-radius: 3px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: #A4B6AF;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0;
}}
QTableWidget {{
    background-color: {SURFACE};
    alternate-background-color: #FAFDFB;
    border: 1px solid {BORDER};
    border-radius: 8px;
    gridline-color: #E4ECE7;
    selection-background-color: #DCECE6;
    selection-color: {INK};
    outline: 0;
}}
QHeaderView::section {{
    background-color: #F6F9F7;
    color: {INK};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 8px 10px;
    font-weight: 600;
}}
"""


def _asset_path(rel: str) -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidate = Path(meipass) / rel
            if candidate.exists():
                return candidate
        exe_candidate = Path(sys.executable).resolve().parent / rel
        if exe_candidate.exists():
            return exe_candidate
    return Path(__file__).resolve().parent / rel


def _format_time(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def pil_to_pixmap(image: Image.Image) -> QPixmap:
    rgb = image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimage = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


def rounded_avatar(image: Image.Image | None, size: int = 52) -> QPixmap:
    canvas = QPixmap(size, size)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(0, 0, size, size, 10, 10)
    painter.setClipPath(path)
    if image is None:
        painter.fillRect(0, 0, size, size, QColor("#DFE8E4"))
        painter.setPen(QColor(MUTED))
        painter.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        painter.drawText(QRect(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "?")
    else:
        pix = pil_to_pixmap(image).scaled(
            size,
            size,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        sx = max(0, (pix.width() - size) // 2)
        sy = max(0, (pix.height() - size) // 2)
        painter.drawPixmap(0, 0, pix, sx, sy, size, size)
    painter.end()
    return canvas


class StageViewport(QWidget):
    """High-DPI stage widget: direct paintEvent scaling and crisp screen-space vector overlays."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 220)
        self._pixmap: QPixmap | None = None
        self._boxes: list[tuple[tuple[float, float, float, float], str, str]] = []
        self._smooth = True
        self._drag_active = False
        self._empty_title = "Sẵn sàng nhận diện khuôn mặt"
        self._empty_hint = "Chọn Mở video, Camera, Tra cứu ảnh hoặc kéo thả tệp vào đây"

    def set_frame(
        self,
        pixmap: QPixmap | None,
        boxes=None,
        *,
        smooth: bool = True,
        empty_title: str | None = None,
        empty_hint: str | None = None,
    ):
        self._pixmap = pixmap
        self._boxes = list(boxes) if boxes else []
        self._smooth = smooth
        if empty_title is not None:
            self._empty_title = empty_title
        if empty_hint is not None:
            self._empty_hint = empty_hint
        self.update()

    def set_image(self, image: Image.Image | None, boxes=None, **kwargs):
        pix = pil_to_pixmap(image) if image is not None else None
        self.set_frame(pix, boxes=boxes, smooth=True, **kwargs)

    def set_drag_active(self, active: bool):
        if self._drag_active != active:
            self._drag_active = active
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg_path = QPainterPath()
        bg_path.addRoundedRect(rect, 9, 9)
        painter.fillPath(bg_path, QColor(STAGE_BG))
        painter.setClipPath(bg_path)

        if self._pixmap is None or self._pixmap.isNull():
            self._paint_empty_state(painter, rect)
        else:
            avail = self.rect().adjusted(4, 4, -4, -4)
            scaled_size = self._pixmap.size().scaled(
                avail.size(), Qt.AspectRatioMode.KeepAspectRatio
            )
            tx = avail.left() + (avail.width() - scaled_size.width()) // 2
            ty = avail.top() + (avail.height() - scaled_size.height()) // 2
            target = QRect(tx, ty, scaled_size.width(), scaled_size.height())

            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._smooth)
            painter.drawPixmap(target, self._pixmap)
            if self._boxes:
                self._paint_overlays(painter, target)

        if self._drag_active:
            painter.fillRect(rect, QColor(15, 118, 110, 42))
            pen = QPen(QColor("#2DD4BF"), 2.5, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(rect.adjusted(4, 4, -4, -4), 7, 7)

            badge_w, badge_h = 240, 36
            bx = rect.center().x() - badge_w / 2
            by = rect.center().y() - badge_h / 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(14, 20, 18, 225))
            painter.drawRoundedRect(QRectF(bx, by, badge_w, badge_h), 18, 18)
            painter.setPen(QColor("#E6FFFA"))
            painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            painter.drawText(
                QRectF(bx, by, badge_w, badge_h),
                Qt.AlignmentFlag.AlignCenter,
                "Thả ảnh hoặc video để nhận diện",
            )
        painter.end()

    def _paint_empty_state(self, painter: QPainter, rect: QRectF):
        cx, cy = rect.center().x(), rect.center().y() - 20
        box = QRectF(cx - 28, cy - 28, 56, 56)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#16231F"))
        painter.drawRoundedRect(box, 14, 14)

        # Corner scan brackets
        pen = QPen(QColor("#2DD4BF"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        arm = 11.0
        l, t, r, b = box.left() + 12, box.top() + 12, box.right() - 12, box.bottom() - 12
        for pts in (
            ((l, t + arm), (l, t), (l + arm, t)),
            ((r - arm, t), (r, t), (r, t + arm)),
            ((l, b - arm), (l, b), (l + arm, b)),
            ((r - arm, b), (r, b), (r, b - arm)),
        ):
            painter.drawPolyline([QPointF(*p) for p in pts])

        painter.setPen(QColor("#E2ECE8"))
        painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        painter.drawText(
            QRectF(24, cy + 40, rect.width() - 48, 26),
            Qt.AlignmentFlag.AlignCenter,
            self._empty_title,
        )

        painter.setPen(QColor("#8FA49C"))
        painter.setFont(QFont("Segoe UI", 9.5))
        painter.drawText(
            QRectF(24, cy + 66, rect.width() - 48, 24),
            Qt.AlignmentFlag.AlignCenter,
            self._empty_hint,
        )

    def _paint_overlays(self, painter: QPainter, target: QRect):
        font = QFont("Segoe UI", 9.5, QFont.Weight.Bold)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        tw_pad = 14
        th = metrics.height() + 7

        for bbox, tag, color_hex in self._boxes:
            x1 = target.left() + bbox[0] * target.width()
            y1 = target.top() + bbox[1] * target.height()
            x2 = target.left() + bbox[2] * target.width()
            y2 = target.top() + bbox[3] * target.height()
            bw = max(14.0, x2 - x1)
            bh = max(14.0, y2 - y1)

            base = QColor(color_hex)
            soft = QColor(base)
            soft.setAlpha(190)

            # Subtle full rounded frame
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(soft, 1.6))
            painter.drawRoundedRect(QRectF(x1, y1, bw, bh), 7, 7)

            # Crisp bright corner brackets
            arm = max(7.0, min(18.0, bw * 0.24, bh * 0.24))
            painter.setPen(QPen(base, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            rx2, ry2 = x1 + bw, y1 + bh
            for pts in (
                ((x1, y1 + arm), (x1, y1), (x1 + arm, y1)),
                ((rx2 - arm, y1), (rx2, y1), (rx2, y1 + arm)),
                ((x1, ry2 - arm), (x1, ry2), (x1 + arm, ry2)),
                ((rx2 - arm, ry2), (rx2, ry2), (rx2, ry2 - arm)),
            ):
                painter.drawPolyline([QPointF(*p) for p in pts])

            # Screen-space pill badge
            tw = metrics.horizontalAdvance(tag) + tw_pad
            tx = max(float(target.left() + 4), min(x1, float(target.right() - tw - 4)))
            ty = y1 - th - 5
            if ty < target.top() + 4:
                ty = min(y1 + 5, float(target.bottom() - th - 4))

            pill_rect = QRectF(tx, ty, tw, th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(base)
            painter.drawRoundedRect(pill_rect, 5, 5)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, tag)


class PersonMatchCard(QFrame):
    def __init__(self, name: str, profile_id: int, score: float, avatar: QPixmap):
        super().__init__()
        self.profile_id = profile_id
        self.setObjectName("PersonCard")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(10)

        pic = QLabel()
        pic.setFixedSize(52, 52)
        pic.setPixmap(avatar)
        row.addWidget(pic)

        info = QVBoxLayout()
        info.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        self.name_lbl = QLabel(name)
        self.name_lbl.setStyleSheet(f"color: {INK}; font-size: 13px; font-weight: 700;")
        top.addWidget(self.name_lbl, 1)

        self.score_lbl = QLabel()
        self.score_lbl.setStyleSheet(
            f"background: {ACCENT_SOFT}; color: {ACCENT}; border-radius: 6px; "
            f"padding: 1px 6px; font-size: 11px; font-weight: 700;"
        )
        top.addWidget(self.score_lbl)
        info.addLayout(top)

        meta = QLabel(f"Hồ sơ #{profile_id}")
        meta.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        info.addWidget(meta)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        info.addWidget(self.bar)
        row.addLayout(info, 1)

        self.update_score(name, score)

    def update_score(self, name: str, score: float):
        if self.name_lbl.text() != name:
            self.name_lbl.setText(name)
        self.score_lbl.setText(f"{score:.2f}")
        self.bar.setValue(max(5, min(100, int(round(score * 100)))))


class AdminAuthDialog(QDialog):
    """First-time admin setup or encrypted login dialog."""

    def __init__(self, parent, auth: AdminAuth):
        super().__init__(parent)
        self.auth = auth
        self.setup_mode = not auth.is_configured()
        self.setModal(True)
        self.setFixedWidth(380)
        self.setWindowTitle(
            "Thiết lập Quản trị viên" if self.setup_mode else "Đăng nhập Quản trị viên"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel(
            "Tạo tài khoản Quản trị (lần đầu)"
            if self.setup_mode
            else "Xác thực Quản trị viên"
        )
        title.setStyleSheet(f"color: {INK}; font-size: 16px; font-weight: 700;")
        layout.addWidget(title)

        desc = QLabel(
            "Thông tin đăng nhập được mã hóa scrypt + muối ngẫu nhiên, không lưu dạng rõ."
            if self.setup_mode
            else "Nhập tài khoản và mật khẩu quản trị để mở khóa cơ sở dữ liệu."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        layout.addWidget(desc)

        form = QFormLayout()
        form.setSpacing(8)
        self.user_input = QLineEdit()
        self.user_input.setPlaceholderText("Tên đăng nhập (≥ 3 ký tự)")
        form.addRow("Tài khoản:", self.user_input)

        self.pass_input = QLineEdit()
        self.pass_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.pass_input.setPlaceholderText("Mật khẩu (≥ 8 ký tự)")
        form.addRow("Mật khẩu:", self.pass_input)

        self.confirm_input = None
        if self.setup_mode:
            self.confirm_input = QLineEdit()
            self.confirm_input.setEchoMode(QLineEdit.EchoMode.Password)
            self.confirm_input.setPlaceholderText("Nhập lại mật khẩu")
            form.addRow("Xác nhận:", self.confirm_input)
        layout.addLayout(form)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color: {ERROR}; font-size: 12px; font-weight: 600;")
        layout.addWidget(self.error_label)

        actions = QHBoxLayout()
        actions.addStretch(1)
        cancel_btn = QPushButton("Hủy")
        cancel_btn.clicked.connect(self.reject)
        self.submit_btn = QPushButton("Tạo & Mở khóa" if self.setup_mode else "Đăng nhập")
        self.submit_btn.setObjectName("PrimaryButton")
        self.submit_btn.setDefault(True)
        self.submit_btn.clicked.connect(self._submit)
        actions.addWidget(cancel_btn)
        actions.addWidget(self.submit_btn)
        layout.addLayout(actions)

        self.user_input.setFocus()

    def _submit(self):
        username = self.user_input.text()
        password = self.pass_input.text()
        try:
            if self.setup_mode:
                if password != self.confirm_input.text():
                    self.error_label.setText("Mật khẩu xác nhận không khớp.")
                    return
                self.auth.setup(username, password)
                self.accept()
                return
            if self.auth.verify(username, password):
                self.accept()
                return
            self.error_label.setText("Sai tài khoản hoặc mật khẩu.")
            self.pass_input.clear()
            self.pass_input.setFocus()
        except (ValueError, AdminAuthError) as error:
            self.error_label.setText(str(error))


class ChangePasswordDialog(QDialog):
    def __init__(self, parent, auth: AdminAuth):
        super().__init__(parent)
        self.auth = auth
        self.setModal(True)
        self.setFixedWidth(380)
        self.setWindowTitle("Đổi mật khẩu Quản trị")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(8)
        self.current_input = QLineEdit()
        self.current_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.new_input = QLineEdit()
        self.new_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.new_input.setPlaceholderText("Ít nhất 8 ký tự")
        self.confirm_input = QLineEdit()
        self.confirm_input.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("Mật khẩu cũ:", self.current_input)
        form.addRow("Mật khẩu mới:", self.new_input)
        form.addRow("Nhập lại:", self.confirm_input)
        layout.addLayout(form)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color: {ERROR}; font-size: 12px; font-weight: 600;")
        layout.addWidget(self.error_label)

        actions = QHBoxLayout()
        actions.addStretch(1)
        cancel_btn = QPushButton("Hủy")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Cập nhật")
        save_btn.setObjectName("PrimaryButton")
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._submit)
        actions.addWidget(cancel_btn)
        actions.addWidget(save_btn)
        layout.addLayout(actions)

    def _submit(self):
        if self.new_input.text() != self.confirm_input.text():
            self.error_label.setText("Mật khẩu mới nhập lại không khớp.")
            return
        try:
            self.auth.change_password(self.current_input.text(), self.new_input.text())
        except (ValueError, AdminAuthError) as error:
            self.error_label.setText(str(error))
            return
        self.accept()


class EnrollDialog(QDialog):
    """Unified dialog: enroll a brand-new user OR add photos to an existing user."""

    def __init__(self, parent, profiles, preselected_name: str = ""):
        super().__init__(parent)
        self.profiles_by_name = {p.name.casefold(): p for p in profiles}
        self.selected_paths: list[Path] = []
        self.setModal(True)
        self.setMinimumWidth(440)
        self.setWindowTitle("Thêm người dùng / Ảnh mẫu")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        lbl = QLabel("Chọn người đã có để bổ sung ảnh, hoặc nhập tên mới để tạo hồ sơ:")
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        layout.addWidget(lbl)

        self.name_combo = QComboBox()
        self.name_combo.setEditable(True)
        self.name_combo.lineEdit().setPlaceholderText("Nhập tên mới hoặc chọn người đã có…")
        for p in profiles:
            self.name_combo.addItem(p.name, p.id)
        if preselected_name:
            self.name_combo.setCurrentText(preselected_name)
        else:
            self.name_combo.setCurrentText("")
        self.name_combo.currentTextChanged.connect(self._update_hint)
        layout.addWidget(self.name_combo)

        pick_row = QHBoxLayout()
        pick_btn = QPushButton(f"Chọn ảnh chân dung (1–{MAX_BATCH} ảnh)…")
        pick_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        pick_btn.clicked.connect(self._pick_files)
        pick_row.addWidget(pick_btn)
        clear_btn = QPushButton("Xóa danh sách")
        clear_btn.setObjectName("GhostChip")
        clear_btn.clicked.connect(self._clear_files)
        pick_row.addWidget(clear_btn)
        pick_row.addStretch(1)
        layout.addLayout(pick_row)

        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(130)
        layout.addWidget(self.file_list)

        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(f"color: {ACCENT}; font-size: 12px; font-weight: 600;")
        layout.addWidget(self.hint_label)

        actions = QHBoxLayout()
        actions.addStretch(1)
        cancel_btn = QPushButton("Hủy")
        cancel_btn.clicked.connect(self.reject)
        self.save_btn = QPushButton("Lưu vào DB")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self.accept)
        actions.addWidget(cancel_btn)
        actions.addWidget(self.save_btn)
        layout.addLayout(actions)

        self._update_hint()

    def _pick_files(self):
        names, _ = QFileDialog.getOpenFileNames(
            self, f"Chọn tối đa {MAX_BATCH} ảnh chân dung", "", IMAGE_FILTER
        )
        if not names:
            return
        if len(names) > MAX_BATCH:
            QMessageBox.warning(self, "Quá giới hạn", f"Chỉ chọn tối đa {MAX_BATCH} ảnh mỗi lần.")
            return
        self.selected_paths = [Path(n) for n in names]
        self.file_list.clear()
        for p in self.selected_paths:
            self.file_list.addItem(p.name)
        self._update_hint()

    def _clear_files(self):
        self.selected_paths = []
        self.file_list.clear()
        self._update_hint()

    def _update_hint(self):
        name = " ".join(self.name_combo.currentText().split())
        existing = self.profiles_by_name.get(name.casefold()) if name else None
        count = len(self.selected_paths)
        if not name:
            self.hint_label.setText("Nhập tên người dùng và chọn ảnh chân dung.")
        elif existing is not None:
            self.hint_label.setText(
                f"Hồ sơ đã tồn tại (#{existing.id}) · Sẽ bổ sung {count} ảnh mẫu mới."
            )
        else:
            self.hint_label.setText(f"Tạo người dùng mới \"{name}\" với {count} ảnh mẫu.")
        self.save_btn.setEnabled(bool(name) and 1 <= count <= MAX_BATCH)

    def result_payload(self):
        name = " ".join(self.name_combo.currentText().split())
        existing = self.profiles_by_name.get(name.casefold())
        if existing is not None:
            return {"profile_id": existing.id}, self.selected_paths
        return {"name": name}, self.selected_paths


class AdminPanel(QWidget):
    """Protected Admin DB workspace: inspect SQLite, add users/photos, rename, delete."""

    def __init__(
        self,
        directory: FaceDirectory,
        auth: AdminAuth,
        executor: ThreadPoolExecutor,
        on_change=None,
        on_lock=None,
    ):
        super().__init__()
        self.directory = directory
        self.auth = auth
        self.executor = executor
        self.on_change = on_change
        self.on_lock = on_lock
        self.pending = None
        self._last_action = ""
        self._all_profiles = []
        self._avatar_cache: dict[int, QPixmap] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Top DB stats & security bar
        stats_card = QFrame()
        stats_card.setObjectName("Card")
        stats_row = QHBoxLayout(stats_card)
        stats_row.setContentsMargins(14, 10, 14, 10)
        stats_row.setSpacing(10)

        self.db_path_label = QLabel("DB: —")
        self.db_path_label.setStyleSheet(f"color: {INK}; font-size: 12.5px; font-weight: 700;")
        stats_row.addWidget(self.db_path_label, 1)

        self.stat_users = QLabel("0 người dùng")
        self.stat_users.setObjectName("Badge")
        self.stat_samples = QLabel("0 mẫu")
        self.stat_samples.setObjectName("TelemetryPill")
        self.stat_size = QLabel("0 KB")
        self.stat_size.setObjectName("TelemetryPill")
        for pill in (self.stat_users, self.stat_samples, self.stat_size):
            stats_row.addWidget(pill)

        pw_btn = QPushButton("Đổi mật khẩu")
        pw_btn.setObjectName("GhostChip")
        pw_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        pw_btn.clicked.connect(self.change_password)
        stats_row.addWidget(pw_btn)

        lock_btn = QPushButton("Khóa Admin")
        lock_btn.setObjectName("DangerButton")
        lock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        lock_btn.clicked.connect(lambda: self.on_lock() if self.on_lock else None)
        stats_row.addWidget(lock_btn)
        layout.addWidget(stats_card)

        # Search + streamlined Admin actions
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Tìm người dùng theo tên hoặc #ID…")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._apply_filter)
        bar.addWidget(self.search_input, 1)

        self.enroll_btn = QPushButton("+ Thêm người / Ảnh")
        self.enroll_btn.setObjectName("PrimaryButton")
        self.enroll_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.enroll_btn.clicked.connect(self.open_enroll_dialog)
        bar.addWidget(self.enroll_btn)

        self.rename_btn = QPushButton("Đổi tên")
        self.delete_user_btn = QPushButton("Xóa người dùng")
        self.delete_user_btn.setObjectName("DangerButton")
        self.refresh_btn = QPushButton("Làm mới")

        for btn, handler in (
            (self.rename_btn, self.rename_user),
            (self.delete_user_btn, self.delete_user),
            (self.refresh_btn, lambda: self.refresh()),
        ):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(handler)
            bar.addWidget(btn)
        self.selection_actions = [self.rename_btn, self.delete_user_btn]
        layout.addLayout(bar)

        # 60% User table / 40% Selected user & DB samples inspector
        body = QHBoxLayout()
        body.setSpacing(12)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 10, 12, 10)
        table_layout.setSpacing(6)
        t_head = QLabel("Danh sách người dùng")
        t_head.setStyleSheet(f"color: {INK}; font-size: 13.5px; font-weight: 700;")
        table_layout.addWidget(t_head)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Ảnh", "Tên người dùng", "Số mẫu", "Mã #ID"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(50)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 56)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        table_layout.addWidget(self.table, 1)
        body.addWidget(table_card, 6)

        detail_card = QFrame()
        detail_card.setObjectName("Card")
        detail_card.setMinimumWidth(300)
        detail_layout = QVBoxLayout(detail_card)
        detail_layout.setContentsMargins(14, 12, 14, 12)
        detail_layout.setSpacing(8)

        self.detail_title = QLabel("Chi tiết hồ sơ")
        self.detail_title.setStyleSheet(f"color: {INK}; font-size: 13.5px; font-weight: 700;")
        detail_layout.addWidget(self.detail_title)

        self.detail_sub = QLabel("Chọn một người dùng để xem hoặc xóa từng ảnh mẫu trong DB.")
        self.detail_sub.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        self.detail_sub.setWordWrap(True)
        detail_layout.addWidget(self.detail_sub)

        self.samples_scroll = QScrollArea()
        self.samples_scroll.setWidgetResizable(True)
        self.samples_container = QWidget()
        self.samples_container.setStyleSheet("background: transparent;")
        self.samples_layout = QVBoxLayout(self.samples_container)
        self.samples_layout.setContentsMargins(0, 0, 2, 0)
        self.samples_layout.setSpacing(8)
        self.samples_layout.addStretch(1)
        self.samples_scroll.setWidget(self.samples_container)
        detail_layout.addWidget(self.samples_scroll, 1)
        body.addWidget(detail_card, 4)
        layout.addLayout(body, 1)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        layout.addWidget(self.status_label)

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(50)
        self.poll_timer.timeout.connect(self._finish_job)

    def _get_avatar(self, profile_id: int) -> QPixmap:
        if profile_id not in self._avatar_cache:
            self._avatar_cache[profile_id] = rounded_avatar(
                self.directory.profile_photo(profile_id), size=38
            )
        return self._avatar_cache[profile_id]

    def refresh(self, selected_id=None):
        try:
            st = self.directory.stats()
            self._all_profiles = self.directory.profiles()
        except (OSError, sqlite3.Error) as error:
            self.status_label.setText(f"Không đọc được DB: {error}")
            self._set_buttons()
            return False

        self._avatar_cache.clear()
        size_kb = st["size_bytes"] / 1024
        size_txt = f"{size_kb / 1024:.2f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB"
        self.db_path_label.setText(f"SQLite: {st['path'].name}")
        self.db_path_label.setToolTip(str(st["path"]))
        self.stat_users.setText(f"{st['profiles']} người dùng")
        self.stat_samples.setText(f"{st['samples']} mẫu · {st['vector_dim']}d")
        self.stat_size.setText(size_txt)

        self._apply_filter(selected_id=selected_id)
        return True

    def _apply_filter(self, _text=None, selected_id=None):
        query = self.search_input.text().strip().lower()
        rows = [
            p for p in self._all_profiles
            if not query or query in p.name.lower() or query == str(p.id) or query == f"#{p.id}"
        ]
        self.table.setRowCount(len(rows))
        selected_row = None
        for r, prof in enumerate(rows):
            avatar_lbl = QLabel()
            avatar_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            avatar_lbl.setPixmap(self._get_avatar(prof.id))
            self.table.setCellWidget(r, 0, avatar_lbl)

            name_item = QTableWidgetItem(prof.name)
            name_item.setData(Qt.ItemDataRole.UserRole, prof.id)
            count_item = QTableWidgetItem(str(prof.sample_count))
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            id_item = QTableWidgetItem(f"#{prof.id}")
            id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.table.setItem(r, 1, name_item)
            self.table.setItem(r, 2, count_item)
            self.table.setItem(r, 3, id_item)
            if selected_id is not None and prof.id == selected_id:
                selected_row = r

        if selected_row is not None:
            self.table.selectRow(selected_row)
            self.table.scrollToItem(self.table.item(selected_row, 1))
        elif rows and not self.table.selectionModel().selectedRows():
            self.table.selectRow(0)
        else:
            self._on_selection_changed()
        self._set_buttons()

    def _selected_profile(self):
        row = self.table.currentRow()
        if row < 0 or self.table.item(row, 1) is None:
            return None
        pid = int(self.table.item(row, 1).data(Qt.ItemDataRole.UserRole))
        name = self.table.item(row, 1).text()
        return pid, name

    def _on_selection_changed(self):
        self._set_buttons()
        sel = self._selected_profile()
        while self.samples_layout.count():
            item = self.samples_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if sel is None:
            self.detail_title.setText("Chi tiết hồ sơ")
            self.detail_sub.setText("Chọn một người dùng để xem hoặc xóa từng ảnh mẫu trong DB.")
            self.samples_layout.addStretch(1)
            return

        pid, name = sel
        samples = self.directory.profile_samples(pid)
        self.detail_title.setText(f"{name}  (#{pid})")
        self.detail_sub.setText(f"{len(samples)} mẫu vector ArcFace 512 chiều trong DB.")

        if not samples:
            empty = QLabel("Hồ sơ chưa có ảnh mẫu nào.")
            empty.setStyleSheet(f"color: {MUTED}; padding: 16px 0;")
            self.samples_layout.addWidget(empty)
        else:
            for hash_hex, img in samples:
                card = QFrame()
                card.setObjectName("PersonCard")
                row = QHBoxLayout(card)
                row.setContentsMargins(8, 8, 8, 8)
                row.setSpacing(10)

                thumb = QLabel()
                thumb.setFixedSize(52, 52)
                thumb.setPixmap(rounded_avatar(img, size=52))
                row.addWidget(thumb)

                info = QVBoxLayout()
                info.setSpacing(2)
                h_lbl = QLabel(f"SHA-256: {hash_hex[:12]}…")
                h_lbl.setStyleSheet(f"color: {INK}; font-size: 12px; font-weight: 600;")
                info.addWidget(h_lbl)
                dim_lbl = QLabel("Embedding: 512 × float32")
                dim_lbl.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
                info.addWidget(dim_lbl)
                row.addLayout(info, 1)

                del_btn = QPushButton("Xóa ảnh")
                del_btn.setObjectName("DangerButton")
                del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                del_btn.clicked.connect(lambda checked=False, h=hash_hex, p=pid: self.delete_sample(h, p))
                row.addWidget(del_btn)
                self.samples_layout.addWidget(card)
        self.samples_layout.addStretch(1)

    def _set_buttons(self):
        ready = self.pending is None
        has_sel = self._selected_profile() is not None
        self.enroll_btn.setEnabled(ready)
        self.refresh_btn.setEnabled(ready)
        for btn in self.selection_actions:
            btn.setEnabled(ready and has_sel)

    def _save_photos(self, paths, **profile):
        photos = [(p.name, read_photo_path(p)) for p in paths]
        return self.directory.enroll(photos, **profile)

    def open_enroll_dialog(self):
        sel = self._selected_profile()
        dialog = EnrollDialog(self, self._all_profiles, preselected_name=sel[1] if sel else "")
        if dialog.exec() == QDialog.DialogCode.Accepted:
            target, paths = dialog.result_payload()
            self._run_job("enroll", self._save_photos, paths, **target)

    def rename_user(self):
        sel = self._selected_profile()
        if not sel:
            return
        name, ok = QInputDialog.getText(self, "Đổi tên người dùng", "Tên hiển thị:", text=sel[1])
        if ok and name.strip():
            self._run_job("rename", self.directory.rename, sel[0], name)

    def delete_user(self):
        sel = self._selected_profile()
        if not sel:
            return
        pid, name = sel
        answer = QMessageBox.question(
            self,
            "Xóa người dùng",
            f"Xóa hoàn toàn hồ sơ {name} (#{pid}) và toàn bộ ảnh mẫu khỏi DB?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run_job("delete", self.directory.delete, pid)

    def delete_sample(self, hash_hex: str, pid: int):
        answer = QMessageBox.question(
            self,
            "Xóa mẫu ảnh",
            f"Xóa mẫu ảnh {hash_hex[:12]}… khỏi hồ sơ #{pid}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run_job("delete_sample", lambda: (self.directory.delete_sample(hash_hex), pid)[1])

    def change_password(self):
        dialog = ChangePasswordDialog(self, self.auth)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.status_label.setText("Đã cập nhật mật khẩu quản trị.")

    def _run_job(self, action_name, func, *args, **kwargs):
        self._last_action = action_name
        self.pending = self.executor.submit(func, *args, **kwargs)
        self.status_label.setText("Đang cập nhật cơ sở dữ liệu…")
        self._set_buttons()
        self.poll_timer.start()

    def _finish_job(self):
        if self.pending is None or not self.pending.done():
            return
        self.poll_timer.stop()
        future, self.pending = self.pending, None
        try:
            result = future.result()
        except Exception as error:
            self.status_label.setText(f"Lỗi: {error}")
            self._set_buttons()
            return

        selected_id = result.id if hasattr(result, "id") else (result if isinstance(result, int) else None)
        if self.on_change:
            self.on_change()
        self.refresh(selected_id=selected_id)

        if self._last_action in ("enroll", "rename") and hasattr(result, "name"):
            self.status_label.setText(f"Đã lưu {result.name} (#{result.id} · {result.sample_count} mẫu).")
        elif self._last_action == "delete":
            self.status_label.setText("Đã xóa người dùng khỏi DB.")
        elif self._last_action == "delete_sample":
            self.status_label.setText("Đã xóa mẫu ảnh khỏi DB.")


class Matmoc(QWidget):
    def __init__(self):
        super().__init__()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.live_executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.source = None
        self.directory = FaceDirectory()
        self.auth = AdminAuth(self.directory.path)
        self.admin_unlocked = False

        # Live video/camera state
        self.capture = None
        self.stream_is_camera = False
        self.stream_paused = False
        self.current_frame = None
        self.video_fps = 30.0
        self.video_total_frames = 0
        self._seeking = False
        self.live_future = None
        self.live_result = None
        self._stream_gen = 0
        self._live_future_gen = 0
        self._last_live_detections = None
        self._static_state = None
        self._last_probe = 0.0
        self._avatar_cache: dict[int, QPixmap] = {}
        self._roster_cards: dict[int, PersonMatchCard] = {}
        self._roster_order: tuple[int, ...] = ()
        self._roster_empty_msg: str | None = None

        self.setWindowTitle("matmoc · Nhận diện khuôn mặt")
        icon_path = _asset_path("assets/matmoc.ico")
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(1260, 780)
        self.setMinimumSize(940, 600)
        self.setAcceptDrops(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 12)
        root.setSpacing(10)

        # Clean single-row production header
        header = QHBoxLayout()
        header.setSpacing(8)
        brand = QLabel("matmoc")
        brand.setStyleSheet(f"color: {INK}; font-size: 20px; font-weight: 800; letter-spacing: -0.3px;")
        header.addWidget(brand)

        nav_wrap = QFrame()
        nav_wrap.setStyleSheet("background: #E8EFEC; border-radius: 9px;")
        nav_row = QHBoxLayout(nav_wrap)
        nav_row.setContentsMargins(3, 3, 3, 3)
        nav_row.setSpacing(3)
        self.live_tab_btn = QPushButton("Nhận diện")
        self.live_tab_btn.setObjectName("NavTab")
        self.live_tab_btn.setCheckable(True)
        self.live_tab_btn.setChecked(True)
        self.live_tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.live_tab_btn.clicked.connect(lambda: self.switch_tab(0))
        self.admin_tab_btn = QPushButton("🔒 Quản trị")
        self.admin_tab_btn.setObjectName("NavTab")
        self.admin_tab_btn.setCheckable(True)
        self.admin_tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.admin_tab_btn.clicked.connect(lambda: self.switch_tab(1))
        nav_row.addWidget(self.live_tab_btn)
        nav_row.addWidget(self.admin_tab_btn)
        header.addSpacing(8)
        header.addWidget(nav_wrap)
        header.addStretch(1)

        self.live_actions_wrap = QWidget()
        self.live_actions_wrap.setStyleSheet("background: transparent;")
        live_actions = QHBoxLayout(self.live_actions_wrap)
        live_actions.setContentsMargins(0, 0, 0, 0)
        live_actions.setSpacing(8)
        self.video_button = QPushButton("Mở video")
        self.video_button.setObjectName("PrimaryButton")
        self.video_button.setToolTip("Mở tệp video (Ctrl+Shift+O)")
        self.video_button.clicked.connect(self.choose_video)
        self.camera_button = QPushButton("Camera")
        self.camera_button.clicked.connect(self.start_camera)
        self.open_button = QPushButton("Tra cứu ảnh")
        self.open_button.setToolTip("Tra cứu ảnh tĩnh (Ctrl+O)")
        self.open_button.clicked.connect(self.choose_image)
        for button in (self.video_button, self.camera_button, self.open_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            live_actions.addWidget(button)
        header.addWidget(self.live_actions_wrap)
        root.addLayout(header)

        # Stacked workspace: 0 = Live Recognition, 1 = Locked Admin DB
        self.stack = QStackedWidget()
        live_page = QWidget()
        live_page_layout = QVBoxLayout(live_page)
        live_page_layout.setContentsMargins(0, 0, 0, 0)

        panels = QHBoxLayout()
        panels.setSpacing(12)

        # Left (72%): Cinema HD video/camera/image stage
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(14, 12, 14, 12)
        left_layout.setSpacing(8)

        stage_top = QHBoxLayout()
        stage_top.setSpacing(8)
        self.left_title = QLabel("Luồng nhận diện")
        self.left_title.setStyleSheet(f"color: {INK}; font-size: 14px; font-weight: 700;")
        stage_top.addWidget(self.left_title)
        self.telemetry_pill = QLabel("Sẵn sàng")
        self.telemetry_pill.setObjectName("TelemetryPill")
        stage_top.addWidget(self.telemetry_pill)
        stage_top.addStretch(1)

        thresh_lbl = QLabel("Ngưỡng")
        thresh_lbl.setStyleSheet(f"color: {MUTED}; font-size: 12px; font-weight: 600;")
        stage_top.addWidget(thresh_lbl)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.20, 0.80)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(MATCH_THRESHOLD)
        self.threshold_spin.setToolTip(
            "Ngưỡng độ tương đồng cosine ArcFace (0.20–0.80). Cao hơn = khắt khe hơn."
        )
        stage_top.addWidget(self.threshold_spin)

        self.tiling_checkbox = QCheckBox("Tiling (mặt xa)")
        self.tiling_checkbox.setChecked(False)
        self.tiling_checkbox.setToolTip(
            "Chia lưới 2×2 có chồng lấn để phát hiện khuôn mặt nhỏ ở xa trên ảnh/video HD"
        )
        self.tiling_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        stage_top.addWidget(self.tiling_checkbox)
        left_layout.addLayout(stage_top)

        self.stage = StageViewport()
        left_layout.addWidget(self.stage, 1)

        # Compact media control bar (auto-visible when video/camera active)
        self.media_bar = QFrame()
        self.media_bar.setObjectName("MediaBar")
        self.media_bar.setVisible(False)
        media_row = QHBoxLayout(self.media_bar)
        media_row.setContentsMargins(10, 6, 10, 6)
        media_row.setSpacing(10)

        self.pause_button = QPushButton("Tạm dừng")
        self.pause_button.setObjectName("GhostChip")
        self.pause_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pause_button.setToolTip("Tạm dừng / Tiếp tục (Space)")
        self.pause_button.clicked.connect(self.toggle_pause)
        media_row.addWidget(self.pause_button)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.seek_slider.sliderPressed.connect(self._on_seek_pressed)
        self.seek_slider.sliderMoved.connect(self._on_seek_moved)
        self.seek_slider.sliderReleased.connect(self._on_seek_released)
        media_row.addWidget(self.seek_slider, 1)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px; font-weight: 600;")
        media_row.addWidget(self.time_label)

        self.stop_button = QPushButton("Dừng")
        self.stop_button.setObjectName("DangerButton")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.clicked.connect(self.stop_and_reset)
        media_row.addWidget(self.stop_button)
        left_layout.addWidget(self.media_bar)

        panels.addWidget(left_card, 7)

        # Right (28%): Live & static multi-face roster
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_card.setMinimumWidth(290)
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(14, 12, 14, 12)
        right_layout.setSpacing(8)

        right_head = QHBoxLayout()
        right_title = QLabel("Đang xuất hiện")
        right_title.setStyleSheet(f"color: {INK}; font-size: 14px; font-weight: 700;")
        right_head.addWidget(right_title)
        right_head.addStretch(1)
        self.match_count_pill = QLabel("0 khớp")
        self.match_count_pill.setObjectName("Badge")
        right_head.addWidget(self.match_count_pill)
        right_layout.addLayout(right_head)

        self.roster_scroll = QScrollArea()
        self.roster_scroll.setWidgetResizable(True)
        self.roster_container = QWidget()
        self.roster_container.setStyleSheet("background: transparent;")
        self.roster_layout = QVBoxLayout(self.roster_container)
        self.roster_layout.setContentsMargins(0, 0, 2, 0)
        self.roster_layout.setSpacing(8)
        self.roster_scroll.setWidget(self.roster_container)
        right_layout.addWidget(self.roster_scroll, 1)

        self.identity_label = QLabel("Sẵn sàng nhận diện")
        self.identity_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.identity_label.setWordWrap(True)
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 600;")
        right_layout.addWidget(self.identity_label)
        panels.addWidget(right_card, 3)

        live_page_layout.addLayout(panels, 1)
        self.stack.addWidget(live_page)

        self.admin_panel = AdminPanel(
            self.directory,
            self.auth,
            self.executor,
            on_change=self._on_db_changed,
            on_lock=self.lock_admin,
        )
        self.stack.addWidget(self.admin_panel)
        root.addWidget(self.stack, 1)

        self.status_label = QLabel(
            "Sẵn sàng · Kéo thả video hoặc ảnh vào cửa sổ · Ctrl+O (ảnh), Ctrl+Shift+O (video), Space (tạm dừng)."
        )
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(50)
        self.poll_timer.timeout.connect(self.finish)

        self.stream_timer = QTimer(self)
        self.stream_timer.setInterval(33)
        self.stream_timer.timeout.connect(self.update_stream_frame)

        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self.choose_image)
        QShortcut(QKeySequence("Ctrl+Shift+O"), self).activated.connect(self.choose_video)
        QShortcut(QKeySequence("Space"), self).activated.connect(self._space_toggle)

        self._update_roster([], 0, empty_msg="Chưa có khuôn mặt nào khớp hồ sơ.")
        self.threshold_spin.valueChanged.connect(self._reapply_threshold)
        self.set_buttons()
        self.video_button.setFocus()

    def _space_toggle(self):
        if self.stack.currentIndex() != 0:
            return
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QDoubleSpinBox)):
            return
        self.toggle_pause()

    def switch_tab(self, index: int):
        if index == 1 and not self.admin_unlocked:
            dialog = AdminAuthDialog(self, self.auth)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                self.live_tab_btn.setChecked(True)
                self.admin_tab_btn.setChecked(False)
                return
            self.admin_unlocked = True
            self.admin_tab_btn.setText("Quản trị")

        self.stack.setCurrentIndex(index)
        self.live_tab_btn.setChecked(index == 0)
        self.admin_tab_btn.setChecked(index == 1)
        self.live_actions_wrap.setVisible(index == 0)
        if index == 1:
            self.admin_panel.refresh()

    def lock_admin(self):
        self.admin_unlocked = False
        self.admin_tab_btn.setText("🔒 Quản trị")
        self.switch_tab(0)
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setText("Đã khóa khu vực Quản trị.")

    def _on_db_changed(self):
        self._avatar_cache.clear()
        self._clear_roster_layout()
        self._reapply_threshold()

    def set_buttons(self):
        busy = self.pending is not None
        for button in (self.video_button, self.camera_button, self.open_button):
            button.setEnabled(not busy)
        has_video = not busy and self.capture is not None and not self.stream_is_camera
        self.pause_button.setEnabled(has_video)
        self.stop_button.setEnabled(not busy and self.capture is not None)

    def toggle_pause(self):
        if self.capture is None or self.stream_is_camera:
            return
        self.stream_paused = not self.stream_paused
        self.pause_button.setText("Tiếp tục" if self.stream_paused else "Tạm dừng")
        if self.current_frame is not None:
            self._display_bgr_frame(self.current_frame, smooth=self.stream_paused)

    def _get_avatar(self, profile_id: int) -> QPixmap:
        if profile_id not in self._avatar_cache:
            self._avatar_cache[profile_id] = rounded_avatar(self.directory.profile_photo(profile_id))
        return self._avatar_cache[profile_id]

    def _clear_roster_layout(self):
        while self.roster_layout.count():
            item = self.roster_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._roster_cards.clear()
        self._roster_order = ()
        self._roster_empty_msg = None

    def _update_roster(
        self,
        matched_profiles: list[tuple[float, object]],
        total_faces: int,
        empty_msg: str | None = None,
    ):
        self.match_count_pill.setText(f"{len(matched_profiles)} khớp")
        if not matched_profiles:
            msg = empty_msg or (
                "Chưa phát hiện khuôn mặt trong khung hình."
                if total_faces == 0
                else f"Phát hiện {total_faces} khuôn mặt nhưng chưa khớp hồ sơ nào."
            )
            if self._roster_order == () and self._roster_empty_msg == msg:
                return
            self._clear_roster_layout()
            self._roster_empty_msg = msg
            empty = QLabel(msg)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            empty.setStyleSheet(f"color: {MUTED}; padding: 24px 8px;")
            self.roster_layout.addWidget(empty)
            self.roster_layout.addStretch(1)
            return

        new_order = tuple(prof.id for _, prof in matched_profiles)
        if new_order == self._roster_order and all(pid in self._roster_cards for pid in new_order):
            for score, prof in matched_profiles:
                self._roster_cards[prof.id].update_score(prof.name, score)
            return

        self._clear_roster_layout()
        self._roster_order = new_order
        for score, prof in matched_profiles:
            card = PersonMatchCard(prof.name, prof.id, score, self._get_avatar(prof.id))
            self._roster_cards[prof.id] = card
            self.roster_layout.addWidget(card)
        self.roster_layout.addStretch(1)

    def dragEnterEvent(self, event):
        if self.pending is None and self.stack.currentIndex() == 0 and event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].isLocalFile():
                self.stage.set_drag_active(True)
                event.acceptProposedAction()
                return
        event.ignore()

    def dragLeaveEvent(self, event):
        self.stage.set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self.stage.set_drag_active(False)
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            path = Path(urls[0].toLocalFile())
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                self.start_video(path)
            else:
                self.load_image(path)

    def choose_video(self):
        if self.pending is not None:
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Chọn video", "", VIDEO_FILTER)
        if filename:
            self.start_video(Path(filename))

    def choose_image(self):
        if self.pending is not None:
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh chân dung", "", IMAGE_FILTER)
        if filename:
            self.load_image(Path(filename))

    def stop_stream(self):
        self.stream_timer.stop()
        self._stream_gen += 1
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.stream_is_camera = False
        self.stream_paused = False
        self._seeking = False
        self.video_total_frames = 0
        self.pause_button.setText("Tạm dừng")
        self.media_bar.setVisible(False)
        self.current_frame = None
        self.live_result = None
        self._last_live_detections = None
        self._roster_order = ()
        self._roster_empty_msg = None

    def stop_and_reset(self):
        self.stop_stream()
        self._static_state = None
        self.source = None
        self.left_title.setText("Luồng nhận diện")
        self.telemetry_pill.setText("Sẵn sàng")
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 600;")
        self.identity_label.setText("Sẵn sàng nhận diện")
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setText(
            "Sẵn sàng · Kéo thả video hoặc ảnh vào cửa sổ · Ctrl+O (ảnh), Ctrl+Shift+O (video), Space (tạm dừng)."
        )
        self.stage.set_frame(None)
        self._update_roster([], 0, empty_msg="Chưa có khuôn mặt nào khớp hồ sơ.")
        self.set_buttons()

    def start_video(self, path: Path):
        if self.pending is not None:
            return
        self.stop_stream()
        self._static_state = None
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            self.show_error(f"Không mở được video {path.name}.")
            return
        self.capture = cap
        self.source = path
        self.stream_is_camera = False

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.video_fps = raw_fps if 5.0 <= raw_fps <= 120.0 else 30.0
        play_fps = max(15.0, min(60.0, self.video_fps))
        self.stream_timer.setInterval(max(16, int(round(1000.0 / play_fps))))
        self.video_total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

        self.media_bar.setVisible(True)
        self.pause_button.setVisible(True)
        self.seek_slider.setVisible(self.video_total_frames > 0)
        self.seek_slider.setRange(0, max(0, self.video_total_frames - 1))
        self.seek_slider.setValue(0)
        total_sec = self.video_total_frames / self.video_fps if self.video_total_frames else 0.0
        self.time_label.setText(f"00:00 / {_format_time(total_sec)}")

        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.left_title.setText(f"Video · {path.name}")
        self.telemetry_pill.setText(f"{vw}×{vh} · Đang nạp model AI…")
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 600;")
        self.identity_label.setText("Đang quét khung hình…")
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setText(f"Đang phát {path.name} ({self.video_fps:.0f} fps, lặp vòng tự động).")
        self._update_roster([], 0, empty_msg="Đang quét khuôn mặt…")
        self.set_buttons()
        self.stream_timer.start()

    def start_camera(self):
        if self.pending is not None:
            return
        self.stop_stream()
        self._static_state = None
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            self.show_error("Không mở được camera. Hãy kiểm tra thiết bị hoặc quyền truy cập.")
            return
        self.capture = cap
        self.source = Path("camera-live.png")
        self.stream_is_camera = True
        self.stream_timer.setInterval(33)

        self.media_bar.setVisible(True)
        self.pause_button.setVisible(False)
        self.seek_slider.setVisible(False)
        self.time_label.setText("Trực tiếp")

        self.left_title.setText("Camera trực tiếp")
        self.telemetry_pill.setText("Live · Đang nạp model AI…")
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 600;")
        self.identity_label.setText("Đang chờ khuôn mặt…")
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setText("Camera đang chạy thời gian thực.")
        self._update_roster([], 0, empty_msg="Đang chờ khuôn mặt…")
        self.set_buttons()
        self.stream_timer.start()

    def _on_seek_pressed(self):
        self._seeking = True

    def _on_seek_moved(self, frame_idx: int):
        if self.video_fps > 0 and self.video_total_frames > 0:
            cur_s = frame_idx / self.video_fps
            tot_s = self.video_total_frames / self.video_fps
            self.time_label.setText(f"{_format_time(cur_s)} / {_format_time(tot_s)}")

    def _on_seek_released(self):
        self._seeking = False
        if self.capture is None or self.stream_is_camera:
            return
        target_frame = self.seek_slider.value()
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = self.capture.read()
        if ok and frame is not None:
            self.current_frame = frame
            self._last_probe = 0.0
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._submit_live_probe(rgb)
            self._display_bgr_frame(frame, smooth=self.stream_paused)

    def _match_detections(self, detected, width: int, height: int, threshold: float, elapsed_ms: int):
        if not detected:
            return [], [], 0, MUTED, "Chưa phát hiện khuôn mặt", elapsed_ms

        matches = self.directory.search_many(
            [vec for _, vec in detected], threshold=threshold
        )
        boxes = []
        best_by_profile = {}
        for (face, _), match in zip(detected, matches):
            x1, y1, x2, y2 = face.bbox
            norm_bbox = (
                max(0.0, x1 / width),
                max(0.0, y1 / height),
                min(1.0, x2 / width),
                min(1.0, y2 / height),
            )
            if match.status == "empty":
                boxes.append((norm_bbox, "Chưa có hồ sơ", MUTED))
            elif match.status == "unknown":
                boxes.append((norm_bbox, f"Người lạ · {match.score:.2f}", ERROR))
            else:
                boxes.append((norm_bbox, f"{match.profile.name} · {match.score:.2f}", ACCENT))
                prev = best_by_profile.get(match.profile.id)
                if prev is None or match.score > prev[0]:
                    best_by_profile[match.profile.id] = (match.score, match.profile)

        matched_profiles = sorted(best_by_profile.values(), key=lambda item: item[0], reverse=True)
        if matched_profiles:
            return (
                boxes,
                matched_profiles,
                len(detected),
                ACCENT,
                f"Khớp {len(matched_profiles)}/{len(detected)} khuôn mặt",
                elapsed_ms,
            )
        if matches[0].status == "empty":
            return boxes, [], len(detected), MUTED, "Chưa có hồ sơ trong cơ sở dữ liệu.", elapsed_ms
        best_unknown = max(m.score for m in matches if m.score is not None)
        return (
            boxes,
            [],
            len(detected),
            ERROR,
            f"Phát hiện {len(detected)} mặt · Không khớp (cao nhất {best_unknown:.3f})",
            elapsed_ms,
        )

    def _detect_frame(self, rgb, use_tiling: bool = False):
        t0 = monotonic()
        encoder = self.directory.get_encoder()
        h, w = rgb.shape[:2]
        detected = encoder.detect_and_encode(rgb, use_tiling=use_tiling)
        elapsed_ms = int(round((monotonic() - t0) * 1000))
        return detected, w, h, elapsed_ms

    def _submit_live_probe(self, rgb):
        if self.live_future is not None:
            return
        self._last_probe = monotonic()
        self._live_future_gen = self._stream_gen
        use_tiling = self.tiling_checkbox.isChecked()
        self.live_future = self.live_executor.submit(
            self._detect_frame, rgb.copy(), use_tiling
        )

    def _apply_live_detections(self, detected, width: int, height: int, elapsed_ms: int):
        threshold = float(self.threshold_spin.value())
        self.live_result = self._match_detections(detected, width, height, threshold, elapsed_ms)
        _, matched_profiles, total_faces, color, identity_text, elapsed_ms = self.live_result
        self.identity_label.setStyleSheet(f"color: {color}; font-size: 12.5px; font-weight: 600;")
        self.identity_label.setText(identity_text)
        mode_tag = "Tiling ON" if self.tiling_checkbox.isChecked() else "1× HD"
        self.telemetry_pill.setText(
            f"{total_faces} mặt · {len(matched_profiles)} khớp · {elapsed_ms} ms · {mode_tag}"
        )
        self._update_roster(matched_profiles, total_faces)

    def _apply_static_result(self, photo: Image.Image, detected, elapsed_ms: int):
        threshold = float(self.threshold_spin.value())
        boxes, matched_profiles, total_faces, color, identity, elapsed_ms = self._match_detections(
            detected, photo.width, photo.height, threshold, elapsed_ms
        )
        self.stage.set_image(photo, boxes=boxes)
        mode_tag = "Tiling ON" if self.tiling_checkbox.isChecked() else "1× HD"
        self.telemetry_pill.setText(
            f"{total_faces} mặt · {len(matched_profiles)} khớp · {elapsed_ms} ms · {mode_tag}"
        )
        self.identity_label.setStyleSheet(f"color: {color}; font-size: 12.5px; font-weight: 700;")
        self.identity_label.setText(identity)
        self._update_roster(matched_profiles, total_faces)
        if self.source is not None:
            self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
            self.status_label.setText(f"Đã tra cứu {self.source.name} ({total_faces} khuôn mặt).")

    def _reapply_threshold(self):
        if self._static_state is not None:
            self._apply_static_result(*self._static_state)
        elif self.capture is not None and self._last_live_detections is not None:
            self._apply_live_detections(*self._last_live_detections)
            if self.stream_paused and self.current_frame is not None:
                self._display_bgr_frame(self.current_frame, smooth=True)

    def _display_bgr_frame(self, frame, *, smooth: bool, rgb=None):
        if rgb is None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        qimage = QImage(rgb.data, width, height, width * channels, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage)
        boxes = self.live_result[0] if self.live_result else None
        self.stage.set_frame(pixmap, boxes=boxes, smooth=smooth)

    def update_stream_frame(self):
        if self.capture is None:
            return

        if self.live_future is not None and self.live_future.done():
            future, self.live_future = self.live_future, None
            gen = self._live_future_gen
            if gen == self._stream_gen:
                try:
                    detected, w, h, elapsed_ms = future.result()
                except Exception:
                    self.live_result = ([], [], 0, MUTED, "Chưa nhận diện được", 0)
                    self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 600;")
                    self.identity_label.setText("Chưa nhận diện được")
                else:
                    self._last_live_detections = (detected, w, h, elapsed_ms)
                    self._apply_live_detections(detected, w, h, elapsed_ms)
                if self.stream_paused and self.current_frame is not None:
                    self._display_bgr_frame(self.current_frame, smooth=True)

        if self.stream_paused or self._seeking:
            return

        ok, frame = self.capture.read()
        if (not ok or frame is None) and not self.stream_is_camera:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
        if not ok or frame is None:
            return
        if self.stream_is_camera:
            frame = cv2.flip(frame, 1)

        first_frame = self.current_frame is None
        self.current_frame = frame
        if first_frame:
            self.set_buttons()

        if not self.stream_is_camera and self.video_total_frames > 0:
            pos = max(0, min(self.video_total_frames - 1, int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1))
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(pos)
            self.seek_slider.blockSignals(False)
            self.time_label.setText(
                f"{_format_time(pos / self.video_fps)} / {_format_time(self.video_total_frames / self.video_fps)}"
            )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.live_future is None and monotonic() - self._last_probe >= 0.25:
            self._submit_live_probe(rgb)

        self._display_bgr_frame(frame, smooth=False, rgb=rgb)

    def load_image(self, path: Path):
        if self.pending is not None:
            return
        self.stop_stream()
        self._static_state = None
        self.source = Path(path)
        self.left_title.setText(f"Tra cứu ảnh · {self.source.name}")
        self.telemetry_pill.setText(f"{self.source.name} · Đang phân tích…")
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 700;")
        self.identity_label.setText("Đang phân tích khuôn mặt…")
        self._update_roster([], 0, empty_msg="Đang phân tích ảnh…")
        self.stage.set_frame(
            None,
            empty_title="Đang phân tích ảnh…",
            empty_hint=self.source.name,
        )
        use_tiling = self.tiling_checkbox.isChecked()
        self.pending = self.executor.submit(self._analyze_image, self.source, use_tiling)
        self.set_buttons()
        self.poll_timer.start()

    def _analyze_image(self, path: Path, use_tiling: bool):
        data = read_photo_path(path)
        try:
            photo = load_photo(io.BytesIO(data))
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError(f"{path.name} · Không đọc được ảnh.") from error

        rgb = np.asarray(photo)
        t0 = monotonic()
        encoder = self.directory.get_encoder()
        detected = encoder.detect_and_encode(rgb, use_tiling=use_tiling, score_thresh=0.45)
        elapsed_ms = int(round((monotonic() - t0) * 1000))
        return photo, detected, elapsed_ms

    def finish(self):
        if self.pending is None or not self.pending.done():
            return
        self.poll_timer.stop()
        future, self.pending = self.pending, None
        try:
            photo, detected, elapsed_ms = future.result()
        except ValueError as error:
            self._static_state = None
            self.show_error(str(error))
        except Exception:
            self._static_state = None
            self.show_error("Không đọc được ảnh hoặc model. Hãy kiểm tra tệp rồi thử lại.")
        else:
            self._static_state = (photo, detected, elapsed_ms)
            self._apply_static_result(photo, detected, elapsed_ms)
        self.set_buttons()

    def show_error(self, message):
        self.stage.set_frame(
            None,
            empty_title="Không thể xử lý tệp",
            empty_hint=message,
        )
        self.telemetry_pill.setText("Lỗi")
        self.identity_label.setStyleSheet(f"color: {ERROR}; font-size: 12.5px; font-weight: 700;")
        self.identity_label.setText("Lỗi xử lý")
        self._update_roster([], 0, empty_msg=message)
        self.status_label.setStyleSheet(f"color: {ERROR}; font-size: 11.5px;")
        self.status_label.setText(message)

    def closeEvent(self, event):
        self.poll_timer.stop()
        self.stop_stream()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.live_executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def run_self_test(report_path: Path) -> int:
    from recognition import DET_MODEL, REC_MODEL

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    window = Matmoc()
    encoder = window.directory.get_encoder()
    dummy = np.zeros((128, 128, 3), dtype=np.uint8)
    _ = encoder.detect_and_encode(dummy, use_tiling=False)
    st = window.directory.stats()
    payload = {
        "status": "OK",
        "frozen": bool(getattr(sys, "frozen", False)),
        "db_path": str(st["path"]),
        "det_model": str(DET_MODEL),
        "rec_model": str(REC_MODEL),
        "profiles": st["profiles"],
        "samples": st["samples"],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    window.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Analyze a static portrait on startup")
    parser.add_argument("--video", type=Path, help="Start live recognition on a specific video file")
    parser.add_argument("--self-test", type=Path, help="Run headless verification and write report")
    args = parser.parse_args()

    if args.self_test:
        sys.exit(run_self_test(args.self_test))

    app = QApplication.instance() or QApplication(sys.argv)
    icon_path = _asset_path("assets/matmoc.ico")
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    app.setStyleSheet(STYLESHEET)
    window = Matmoc()
    window.show()
    if args.image:
        QTimer.singleShot(100, lambda: window.load_image(args.image))
    elif args.video:
        QTimer.singleShot(100, lambda: window.start_video(args.video))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

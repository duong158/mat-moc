"""Matmoc production desktop application built with PySide6 (SCRFD + ArcFace 512d)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import sys
from time import monotonic

import cv2
from PIL import Image
from PySide6.QtCore import QRect, QTimer, Qt
from PySide6.QtGui import (
    QColor, QFont, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from auth import AdminAuth, AdminAuthError
from gallery import MAX_BATCH, FaceDirectory, read_photo_path
from recognition import FaceEncoder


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
QLabel#StageArea {{
    background-color: {STAGE_BG};
    color: #9FB2AB;
    border-radius: 8px;
    font-size: 14px;
}}
QLabel#PreviewArea {{
    background-color: #EEF3F1;
    color: {MUTED};
    border-radius: 8px;
    font-size: 13px;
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
QLineEdit, QComboBox {{
    background-color: {SURFACE};
    color: {INK};
    border: 1px solid #C6D3CD;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12.5px;
}}
QLineEdit:focus, QComboBox:focus {{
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
QScrollArea {{
    border: none;
    background: transparent;
}}
QTableWidget {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    gridline-color: #E4ECE7;
    selection-background-color: #DCECE6;
    selection-color: {INK};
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


class ImagePanel(QLabel):
    def __init__(self, placeholder="Chưa có nguồn phát", stage=False):
        super().__init__(placeholder)
        self.setObjectName("StageArea" if stage else "PreviewArea")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(180, 180)
        self._pixmap = None
        self._placeholder = placeholder

    def set_image(self, image: Image.Image | None, placeholder="Chưa có ảnh"):
        self._placeholder = placeholder
        self._pixmap = pil_to_pixmap(image) if image is not None else None
        self._refresh()

    def set_pixmap(self, pixmap: QPixmap | None, placeholder="Chưa có nguồn phát"):
        self._placeholder = placeholder
        self._pixmap = pixmap
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        if self._pixmap is None or self.width() < 2 or self.height() < 2:
            self.setPixmap(QPixmap())
            self.setText(self._placeholder)
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class PersonMatchCard(QFrame):
    def __init__(self, name: str, profile_id: int, score: float, avatar: QPixmap):
        super().__init__()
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
        name_lbl = QLabel(name)
        name_lbl.setStyleSheet(f"color: {INK}; font-size: 13px; font-weight: 700;")
        top.addWidget(name_lbl, 1)
        score_lbl = QLabel(f"{score:.2f}")
        score_lbl.setStyleSheet(
            f"background: {ACCENT_SOFT}; color: {ACCENT}; border-radius: 6px; "
            f"padding: 1px 6px; font-size: 11px; font-weight: 700;"
        )
        top.addWidget(score_lbl)
        info.addLayout(top)

        meta = QLabel(f"Hồ sơ #{profile_id}")
        meta.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        info.addWidget(meta)

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(max(5, min(100, int(round(score * 100)))))
        bar.setTextVisible(False)
        info.addWidget(bar)
        row.addLayout(info, 1)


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

    def refresh(self, selected_id=None):
        try:
            st = self.directory.stats()
            self._all_profiles = self.directory.profiles()
        except (OSError, sqlite3.Error) as error:
            self.status_label.setText(f"Không đọc được DB: {error}")
            self._set_buttons()
            return False

        size_kb = st["size_bytes"] / 1024
        size_txt = f"{size_kb / 1024:.2f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB"
        self.db_path_label.setText(f"SQLite: {st['path'].name}")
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
            avatar_lbl.setPixmap(rounded_avatar(self.directory.profile_photo(prof.id), size=38))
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
        self.matched_photo = None
        self.matched_placeholder = "Chưa có kết quả"
        self.source = None
        self.directory = FaceDirectory()
        self.auth = AdminAuth(self.directory.path)
        self.admin_unlocked = False

        # Live video/camera state
        self.capture = None
        self.stream_is_camera = False
        self.stream_paused = False
        self.current_frame = None
        self.live_future = None
        self.live_result = None
        self._last_probe = 0.0
        self._live_encoder = None
        self._avatar_cache: dict[int, QPixmap] = {}
        self._last_roster_key = None

        self.setWindowTitle("matmoc · Nhận diện khuôn mặt")
        self.resize(1240, 760)
        self.setMinimumSize(900, 580)
        self.setAcceptDrops(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 14)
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
        self.video_button.clicked.connect(self.choose_video)
        self.camera_button = QPushButton("Camera")
        self.camera_button.clicked.connect(self.start_camera)
        self.open_button = QPushButton("Tra cứu ảnh")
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

        self.tiling_checkbox = QCheckBox("Tiling (mặt xa)")
        self.tiling_checkbox.setChecked(False)
        self.tiling_checkbox.setToolTip("Chia lưới 2×2 có chồng lấn để phát hiện khuôn mặt nhỏ ở xa trên video HD")
        self.tiling_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        stage_top.addWidget(self.tiling_checkbox)

        self.pause_button = QPushButton("Tạm dừng")
        self.pause_button.setObjectName("GhostChip")
        self.pause_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pause_button.clicked.connect(self.toggle_pause)
        stage_top.addWidget(self.pause_button)
        left_layout.addLayout(stage_top)

        self.query_panel = ImagePanel("Chọn Mở video, Camera hoặc kéo thả tệp vào đây", stage=True)
        left_layout.addWidget(self.query_panel, 1)
        panels.addWidget(left_card, 7)

        # Right (28%): Live multi-face roster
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
        self.roster_empty = QLabel("Chưa có khuôn mặt nào khớp hồ sơ.")
        self.roster_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.roster_empty.setWordWrap(True)
        self.roster_empty.setStyleSheet(f"color: {MUTED}; padding: 24px 8px;")
        self.roster_layout.addWidget(self.roster_empty)
        self.roster_layout.addStretch(1)
        self.roster_scroll.setWidget(self.roster_container)
        right_layout.addWidget(self.roster_scroll, 1)

        self.matched_panel = ImagePanel("Chưa có kết quả")
        self.matched_panel.setVisible(False)
        right_layout.addWidget(self.matched_panel, 1)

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

        self.status_label = QLabel("Sẵn sàng · Kéo thả video hoặc ảnh bất kỳ vào cửa sổ để nhận diện.")
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(50)
        self.poll_timer.timeout.connect(self.finish)

        self.stream_timer = QTimer(self)
        self.stream_timer.setInterval(33)
        self.stream_timer.timeout.connect(self.update_stream_frame)

        shortcut = QShortcut(QKeySequence("Ctrl+O"), self)
        shortcut.activated.connect(self.choose_image)

        self.set_buttons()
        self.video_button.setFocus()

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
        self._last_roster_key = None

    def set_buttons(self):
        busy = self.pending is not None
        for button in (self.video_button, self.camera_button, self.open_button):
            button.setEnabled(not busy)
        self.pause_button.setEnabled(not busy and self.capture is not None and not self.stream_is_camera)

    def toggle_pause(self):
        if self.capture is None or self.stream_is_camera:
            return
        self.stream_paused = not self.stream_paused
        self.pause_button.setText("Tiếp tục" if self.stream_paused else "Tạm dừng")

    def _get_avatar(self, profile_id: int) -> QPixmap:
        if profile_id not in self._avatar_cache:
            self._avatar_cache[profile_id] = rounded_avatar(self.directory.profile_photo(profile_id))
        return self._avatar_cache[profile_id]

    def _update_roster(self, matched_profiles: list[tuple[float, object]], total_faces: int):
        key = tuple((p.id, round(s, 2)) for s, p in matched_profiles) + (total_faces,)
        if key == self._last_roster_key:
            return
        self._last_roster_key = key

        while self.roster_layout.count():
            item = self.roster_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.match_count_pill.setText(f"{len(matched_profiles)} khớp")
        if not matched_profiles:
            msg = (
                "Chưa phát hiện khuôn mặt trong khung hình."
                if total_faces == 0
                else f"Phát hiện {total_faces} khuôn mặt nhưng chưa khớp hồ sơ nào."
            )
            empty = QLabel(msg)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            empty.setStyleSheet(f"color: {MUTED}; padding: 24px 8px;")
            self.roster_layout.addWidget(empty)
        else:
            for score, prof in matched_profiles:
                self.roster_layout.addWidget(
                    PersonMatchCard(prof.name, prof.id, score, self._get_avatar(prof.id))
                )
        self.roster_layout.addStretch(1)

    def dragEnterEvent(self, event):
        if self.pending is None and self.stack.currentIndex() == 0 and event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].isLocalFile():
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            path = Path(urls[0].toLocalFile())
            if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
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
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.stream_is_camera = False
        self.stream_paused = False
        self.pause_button.setText("Tạm dừng")
        self.current_frame = None
        self.live_result = None
        self._last_roster_key = None

    def start_video(self, path: Path):
        if self.pending is not None:
            return
        self.stop_stream()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            self.show_error(f"Không mở được video {path.name}.")
            return
        self.capture = cap
        self.source = path
        self.matched_photo = None
        self.stream_is_camera = False
        self.roster_scroll.setVisible(True)
        self.matched_panel.setVisible(False)
        self._update_roster([], 0)
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.left_title.setText(f"Video · {path.name}")
        self.telemetry_pill.setText(f"{vw}×{vh} · Đang quét")
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 600;")
        self.identity_label.setText("Đang quét khung hình…")
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setText(f"Đang phát {path.name} (lặp vòng tự động).")
        self.set_buttons()
        self.stream_timer.start()

    def start_camera(self):
        if self.pending is not None:
            return
        self.stop_stream()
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
        self.matched_photo = None
        self.stream_is_camera = True
        self.roster_scroll.setVisible(True)
        self.matched_panel.setVisible(False)
        self._update_roster([], 0)
        self.left_title.setText("Camera trực tiếp")
        self.telemetry_pill.setText("Live · Đang quét")
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 12.5px; font-weight: 600;")
        self.identity_label.setText("Đang chờ khuôn mặt…")
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
        self.status_label.setText("Camera đang chạy thời gian thực.")
        self.set_buttons()
        self.stream_timer.start()

    def _recognize_frame(self, rgb, use_tiling=False):
        if self._live_encoder is None:
            self._live_encoder = FaceEncoder()
        h, w = rgb.shape[:2]
        detected = self._live_encoder.detect_and_encode(rgb, use_tiling=use_tiling)
        if not detected:
            return [], [], 0, MUTED, "Chưa phát hiện khuôn mặt"

        matches = self.directory.search_many([vec for _, vec in detected])
        boxes = []
        best_by_profile = {}
        for (face, _), match in zip(detected, matches):
            x1, y1, x2, y2 = face.bbox
            norm_bbox = (max(0.0, x1 / w), max(0.0, y1 / h), min(1.0, x2 / w), min(1.0, y2 / h))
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
            )
        if matches[0].status == "empty":
            return boxes, [], len(detected), MUTED, "Chưa có hồ sơ trong cơ sở dữ liệu."
        best_unknown = max(m.score for m in matches if m.score is not None)
        return (
            boxes,
            [],
            len(detected),
            ERROR,
            f"Phát hiện {len(detected)} mặt · Không khớp (cao nhất {best_unknown:.3f})",
        )

    def update_stream_frame(self):
        if self.capture is None or self.stream_paused:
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

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.live_future is not None and self.live_future.done():
            try:
                self.live_result = self.live_future.result()
            except Exception:
                self.live_result = ([], [], 0, MUTED, "Chưa nhận diện được")
            self.live_future = None
            _, matched_profiles, total_faces, color, identity_text = self.live_result
            self.identity_label.setStyleSheet(f"color: {color}; font-size: 12.5px; font-weight: 600;")
            self.identity_label.setText(identity_text)
            mode_tag = "Tiling ON" if self.tiling_checkbox.isChecked() else "1× HD"
            self.telemetry_pill.setText(f"{total_faces} mặt · {len(matched_profiles)} khớp · {mode_tag}")
            self._update_roster(matched_profiles, total_faces)

        if self.live_future is None and monotonic() - self._last_probe >= 0.25:
            self._last_probe = monotonic()
            use_tiling = self.tiling_checkbox.isChecked()
            self.live_future = self.live_executor.submit(self._recognize_frame, rgb.copy(), use_tiling)

        height, width, channels = rgb.shape
        qimage = QImage(rgb.data, width, height, width * channels, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage.copy())
        if self.live_result and self.live_result[0]:
            pw, ph = pixmap.width(), pixmap.height()
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setFont(QFont("Segoe UI", max(10, pw // 55), QFont.Weight.Bold))
            metrics = painter.fontMetrics()
            pen_width = max(2, pw // 280)
            for bbox, tag, color_hex in self.live_result[0]:
                x1, y1 = int(bbox[0] * pw), int(bbox[1] * ph)
                x2, y2 = int(bbox[2] * pw), int(bbox[3] * ph)
                color = QColor(color_hex)
                painter.setPen(QPen(color, pen_width))
                painter.drawRoundedRect(x1, y1, max(10, x2 - x1), max(10, y2 - y1), 6, 6)
                tw = metrics.horizontalAdvance(tag) + 14
                th = metrics.height() + 6
                tx = min(x1, max(4, pw - tw - 4))
                ty = max(4, y1 - th - 4)
                painter.fillRect(tx, ty, tw, th, color)
                painter.setPen(QColor("#FFFFFF"))
                painter.drawText(tx + 7, ty + th - 5, tag)
            painter.end()
        self.query_panel.set_pixmap(pixmap, placeholder="Đang tải khung hình…")

    def load_image(self, path: Path):
        if self.pending is not None:
            return
        self.stop_stream()
        self.source = Path(path)
        self.left_title.setText(f"Tra cứu ảnh · {self.source.name}")
        self.matched_photo = None
        self.matched_placeholder = "Đang đối chiếu…"
        self.roster_scroll.setVisible(False)
        self.matched_panel.setVisible(True)
        self.match_count_pill.setText("Ảnh tĩnh")
        self.telemetry_pill.setText(self.source.name)
        self.identity_label.setStyleSheet(f"color: {MUTED}; font-size: 13px; font-weight: 700;")
        self.identity_label.setText("Đang phân tích khuôn mặt…")
        self.query_panel.set_image(None, placeholder="Đang xử lý ảnh…")
        self.matched_panel.set_image(None, placeholder="Đang đối chiếu…")
        self.pending = self.executor.submit(self._analyze_image, self.source)
        self.set_buttons()
        self.poll_timer.start()

    def _analyze_image(self, path: Path):
        data = read_photo_path(path)
        [(photo, vector, _)] = self.directory.encode([(path.name, data)])
        match = self.directory.search(vector)
        if match.status == "empty":
            return photo, None, "Chưa có hồ sơ", "Chưa có hồ sơ trong cơ sở dữ liệu.", MUTED
        if match.status == "unknown":
            return (
                photo,
                None,
                "Không tìm thấy người phù hợp",
                f"Không khớp hồ sơ · Điểm {match.score:.3f}",
                ERROR,
            )
        ref_photo = self.directory.profile_photo(match.profile.id)
        return (
            photo,
            ref_photo,
            "Không có ảnh mẫu" if ref_photo is None else "",
            f"{match.profile.name} · Hồ sơ #{match.profile.id} · Điểm {match.score:.3f}",
            ACCENT,
        )

    def finish(self):
        if self.pending is None or not self.pending.done():
            return
        self.poll_timer.stop()
        future, self.pending = self.pending, None
        try:
            query_photo, ref_photo, placeholder, identity, color = future.result()
        except ValueError as error:
            self.show_error(str(error))
        except Exception:
            self.show_error("Không đọc được ảnh hoặc model. Hãy kiểm tra tệp rồi thử lại.")
        else:
            self.query_panel.set_image(query_photo, placeholder="Chưa có ảnh")
            self.matched_panel.set_image(ref_photo, placeholder=placeholder or "Chưa có ảnh")
            self.identity_label.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 700;")
            self.identity_label.setText(identity)
            self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11.5px;")
            self.status_label.setText(f"Đã tra cứu {self.source.name}.")
        self.set_buttons()

    def show_error(self, message):
        self.matched_panel.set_image(None, placeholder="Không thể phân tích")
        self.identity_label.setStyleSheet(f"color: {ERROR}; font-size: 13px; font-weight: 700;")
        self.identity_label.setText("Lỗi xử lý")
        self.status_label.setStyleSheet(f"color: {ERROR}; font-size: 11.5px;")
        self.status_label.setText(message)

    def closeEvent(self, event):
        self.poll_timer.stop()
        self.stop_stream()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.live_executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Analyze a static portrait on startup")
    parser.add_argument("--video", type=Path, help="Start live recognition on a specific video file")
    args = parser.parse_args()

    app = QApplication.instance() or QApplication(sys.argv)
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

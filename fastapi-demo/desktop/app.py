# -*- coding: utf-8 -*-
"""手语识别系统 · 桌面客户端（PyQt5）

功能：
    1. 摄像头实时视频流：30fps 预览 + HUD 叠加（实时徽标、FPS、取景框、手势 & 置信度）
    2. 定时抓帧调用后端 POST /predict 做识别，模型可下拉切换（ResNet18 / AlexNet）
    3. 识别文字累积成翻译文本，可一键语音播报（Windows SAPI / pyttsx3）
    4. 识别记录表格：刷新、修正类别、删除（调用 /records 系列接口）

依赖后端服务：默认 http://127.0.0.1:8000（uvicorn main:app --reload）
本客户端不直接连 MySQL、也不自己加载模型，全部通过 FastAPI 接口完成。

运行：
    d:\\code\\fastapi-demo\\.venv\\Scripts\\python.exe app.py
    d:\\code\\fastapi-demo\\.venv\\Scripts\\python.exe app.py --api http://127.0.0.1:8000
"""

import argparse
import queue
import sys
import threading
import time

import cv2
import numpy as np
import requests
from PyQt5.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
)
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

DEFAULT_API = "http://127.0.0.1:8000"
GESTURE_OPTIONS = ["OK", "比心", "拳头", "手掌", "竖大拇指", "石头", "剪刀", "布", "点赞"]

APP_STYLE = """
QMainWindow, QWidget { background: #eef1f8; color: #1f2430;
    font-family: "Microsoft YaHei", "Segoe UI"; font-size: 13px; }
QLabel { background: transparent; }

/* ---------- 顶部渐变标题栏 ---------- */
QWidget#Header { border-radius: 16px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #3b5bdb, stop:0.55 #5b4de0, stop:1 #7c4de6); }
QLabel#Logo { background: rgba(255, 255, 255, 0.20); border-radius: 20px;
    color: #ffffff; font-size: 20px; font-weight: bold; }
QLabel#AppTitle { color: #ffffff; font-size: 21px; font-weight: bold; }
QLabel#AppSubTitle { color: #dbe2ff; font-size: 12px; }
QLabel#HeaderLabel { color: #e6eaff; font-size: 12px; }
QLabel#StatusPill { background: rgba(255, 255, 255, 0.18); color: #ffffff;
    border-radius: 11px; padding: 4px 12px; font-size: 12px; }
QLabel#StatusPill[state="ok"] { background: rgba(34, 197, 94, 0.30); color: #e8fff0; }
QLabel#StatusPill[state="bad"] { background: rgba(239, 68, 68, 0.32); color: #ffecec; }

/* ---------- 卡片 ---------- */
QWidget#Card { background: #ffffff; border: 1px solid #e6ebf5; border-radius: 14px; }
QLabel#CardTitle { color: #33415c; font-size: 13px; font-weight: bold; }
QLabel#Hint { color: #94a0b8; font-size: 11px; }

/* ---------- 视频区 ---------- */
QLabel#Preview { background: #0b0e17; border-radius: 12px; color: #8b93a7; }

/* ---------- 识别结果 ---------- */
QLabel#GestureName { font-size: 34px; font-weight: bold; color: #3b5bdb; }
QLabel#ConfValue { color: #3b5bdb; font-size: 13px; font-weight: bold; }
QLabel#Chips { color: #63708c; font-size: 12px; }

/* ---------- 控件 ---------- */
QPushButton { background: #3b5bdb; color: #ffffff; border: none; border-radius: 10px;
    padding: 9px 16px; font-weight: bold; }
QPushButton:hover { background: #2f4bc0; }
QPushButton:pressed { background: #2740a6; }
QPushButton:disabled { background: #b9c2d8; color: #f2f4fa; }
QPushButton#Ghost { background: #eef1fb; color: #3b5bdb; }
QPushButton#Ghost:hover { background: #e1e7f8; }
QPushButton#Danger { background: #e5484d; }
QPushButton#Danger:hover { background: #cc3b40; }
QPushButton#OnAir { background: #16a34a; }
QPushButton#OnAir:hover { background: #128a3e; }
QComboBox, QLineEdit { background: #ffffff; border: 1px solid #d7ddec;
    border-radius: 9px; padding: 6px 10px; min-height: 20px; }
QComboBox:hover, QLineEdit:hover { border-color: #b8c3e0; }
QComboBox::drop-down { border: none; width: 22px; }
QCheckBox { color: #4a5673; font-size: 12px; }
QCheckBox::indicator { width: 15px; height: 15px; border-radius: 4px;
    border: 1px solid #c3cce4; background: #ffffff; }
QCheckBox::indicator:checked { background: #3b5bdb; border-color: #3b5bdb; }
QTextEdit { background: #fafbff; border: 1px solid #e2e7f2; border-radius: 10px;
    padding: 8px; font-size: 15px; }
QProgressBar { border: none; border-radius: 7px; background: #eef1fa;
    text-align: center; height: 16px; color: #3b5bdb; font-size: 11px; }
QProgressBar::chunk { border-radius: 7px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3b5bdb, stop:1 #7c4de6); }

/* ---------- 表格 ---------- */
QTableWidget { background: #ffffff; border: 1px solid #e6ebf5; border-radius: 10px;
    gridline-color: #f1f4fb; alternate-background-color: #fafbff; }
QTableWidget::item { padding: 2px 4px; }
QTableWidget::item:selected { background: #e3e9ff; color: #1f2430; }
QHeaderView::section { background: #f3f6fd; color: #44506e; border: none;
    padding: 9px 6px; font-weight: bold; }
QTableCornerButton::section { background: #f3f6fd; border: none; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #cdd6ea; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #b4c1de; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: #cdd6ea; border-radius: 5px; min-width: 30px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
"""


# ---------------------------------------------------------------------------
# 语音播报：独立线程 + 队列，避免阻塞界面
# ---------------------------------------------------------------------------
class Speaker:
    def __init__(self):
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 180)
            for voice in engine.getProperty("voices"):
                tag = ("%s %s" % (voice.name, voice.id)).lower()
                if "chinese" in tag or "zh" in tag or "huihui" in tag:
                    engine.setProperty("voice", voice.id)
                    break
        except Exception:
            engine = None

        while True:
            text = self._queue.get()
            if text is None:
                break
            if engine is None:
                continue
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass

    def say(self, text):
        if text and text.strip():
            self._queue.put(text.strip())


# ---------------------------------------------------------------------------
# 识别请求线程：把抓帧上传到后端，结果通过信号回主线程
# ---------------------------------------------------------------------------
class PredictWorker(QThread):
    ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, api_base, model_key, jpeg_bytes, parent=None):
        super(PredictWorker, self).__init__(parent)
        self.api_base = api_base
        self.model_key = model_key
        self.jpeg_bytes = jpeg_bytes

    def run(self):
        try:
            files = {"file": ("frame.jpg", self.jpeg_bytes, "image/jpeg")}
            resp = requests.post(
                "%s/predict" % self.api_base,
                params={"model": self.model_key},
                files=files,
                timeout=15,
            )
        except requests.RequestException as e:
            self.failed.emit("接口请求失败：%s" % e)
            return

        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            self.failed.emit("识别失败(%d)：%s" % (resp.status_code, detail))
            return

        try:
            self.ok.emit(resp.json())
        except ValueError:
            self.failed.emit("接口返回内容无法解析")


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, api_base=DEFAULT_API, interval_ms=800):
        super(MainWindow, self).__init__()
        self.api_base = api_base.rstrip("/")
        self.interval_ms = interval_ms

        self.cap = None
        self.worker = None
        self.speaker = Speaker()
        self.current_gesture = None
        self.current_confidence = 0.0
        self.last_gesture = None
        self.last_speak_ts = 0.0
        self.recent_gestures = []
        self._fps = 0.0
        self._fps_frames = 0
        self._fps_start = time.monotonic()

        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self.update_preview)
        self.predict_timer = QTimer(self)
        self.predict_timer.timeout.connect(self.capture_and_predict)

        self.setWindowTitle("手语识别系统 · 桌面客户端")
        self.resize(1360, 900)
        self.setMinimumSize(1120, 740)
        self._build_ui()
        self.load_models()
        self.refresh_records()

    # ----------------------------- 通用小工具 -----------------------------
    def make_header_label(self, text):
        label = QLabel(text)
        label.setObjectName("HeaderLabel")
        return label

    @staticmethod
    def apply_shadow(widget):
        effect = QGraphicsDropShadowEffect(widget)
        effect.setBlurRadius(26)
        effect.setOffset(0, 6)
        effect.setColor(QColor(31, 45, 90, 38))
        widget.setGraphicsEffect(effect)

    def create_card(self, title, extra_widget=None):
        """创建统一风格的白色卡片，返回 (卡片, 内容布局)。"""
        card = QWidget()
        card.setObjectName("Card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(10)

        head = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("CardTitle")
        head.addWidget(title_label)
        head.addStretch(1)
        if extra_widget is not None:
            head.addWidget(extra_widget)
        card_layout.addLayout(head)

        self.apply_shadow(card)
        return card, card_layout

    def set_status_pill(self, text, state="idle"):
        self.status_pill.setText(text)
        self.status_pill.setProperty("state", state)
        self.status_pill.style().unpolish(self.status_pill)
        self.status_pill.style().polish(self.status_pill)

    # ----------------------------- 界面搭建 -----------------------------
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(14)

        # ---------- 顶部标题栏 ----------
        header = QWidget()
        header.setObjectName("Header")
        header.setFixedHeight(78)
        self.apply_shadow(header)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(18, 12, 20, 12)
        header_layout.setSpacing(12)

        logo = QLabel("手")
        logo.setObjectName("Logo")
        logo.setFixedSize(40, 40)
        logo.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(logo)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("手语识别系统")
        title.setObjectName("AppTitle")
        subtitle = QLabel("实时视频流 · 手语识别 · 文字翻译 · 语音播报")
        subtitle.setObjectName("AppSubTitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header_layout.addLayout(title_box)
        header_layout.addStretch(1)

        self.status_pill = QLabel("连接中…")
        self.status_pill.setObjectName("StatusPill")
        header_layout.addWidget(self.status_pill)

        header_layout.addSpacing(6)
        header_layout.addWidget(self.make_header_label("服务地址"))
        self.api_edit = QLineEdit(self.api_base)
        self.api_edit.setFixedWidth(200)
        self.api_edit.editingFinished.connect(self.on_api_changed)
        header_layout.addWidget(self.api_edit)

        header_layout.addWidget(self.make_header_label("识别模型"))
        self.model_combo = QComboBox()
        self.model_combo.setFixedWidth(140)
        header_layout.addWidget(self.model_combo)

        self.speak_check = QPushButton("语音播报：开")
        self.speak_check.setObjectName("Ghost")
        self.speak_check.setCheckable(True)
        self.speak_check.setChecked(True)
        self.speak_check.clicked.connect(self.on_speak_toggle)
        header_layout.addWidget(self.speak_check)

        outer.addWidget(header)

        # ---------- 主体 ----------
        body = QHBoxLayout()
        body.setSpacing(14)

        # ========== 左：实时视频流 ==========
        live_hint = QLabel("30 FPS 预览 · 识别间隔 0.8s")
        live_hint.setObjectName("Hint")
        camera_card, camera_layout = self.create_card("实时视频流", live_hint)

        self.preview_label = QLabel("摄像头未开启\n点击下方「开启摄像头」开始实时预览")
        self.preview_label.setObjectName("Preview")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(560, 330)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        camera_layout.addWidget(self.preview_label, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.camera_btn = QPushButton("开启摄像头")
        self.camera_btn.clicked.connect(self.toggle_camera)
        self.recognize_btn = QPushButton("开始识别")
        self.recognize_btn.setObjectName("Ghost")
        self.recognize_btn.clicked.connect(self.toggle_recognize)
        self.recognize_btn.setEnabled(False)
        self.upload_btn = QPushButton("选择图片识别")
        self.upload_btn.setObjectName("Ghost")
        self.upload_btn.clicked.connect(self.pick_image)
        self.mirror_check = QCheckBox("镜像画面")
        self.mirror_check.setChecked(True)
        btn_row.addWidget(self.camera_btn)
        btn_row.addWidget(self.recognize_btn)
        btn_row.addWidget(self.upload_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.mirror_check)
        camera_layout.addLayout(btn_row)
        body.addWidget(camera_card, 3)

        # ========== 右：识别结果 + 翻译 ==========
        right_column = QVBoxLayout()
        right_column.setSpacing(14)

        result_card, result_layout = self.create_card("当前识别")

        self.gesture_label = QLabel("等待识别")
        self.gesture_label.setObjectName("GestureName")
        self.gesture_label.setAlignment(Qt.AlignCenter)
        self.gesture_label.setMinimumHeight(58)
        result_layout.addWidget(self.gesture_label)

        conf_row = QHBoxLayout()
        conf_title = QLabel("置信度")
        conf_title.setObjectName("Hint")
        self.conf_label = QLabel("--")
        self.conf_label.setObjectName("ConfValue")
        conf_row.addWidget(conf_title)
        conf_row.addStretch(1)
        conf_row.addWidget(self.conf_label)
        result_layout.addLayout(conf_row)

        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setFormat("")
        result_layout.addWidget(self.conf_bar)

        self.chips_label = QLabel("最近识别：—")
        self.chips_label.setObjectName("Chips")
        self.chips_label.setWordWrap(True)
        result_layout.addWidget(self.chips_label)
        right_column.addWidget(result_card, 0)

        text_card, text_layout = self.create_card("翻译文字")
        self.text_area = QTextEdit()
        self.text_area.setReadOnly(True)
        self.text_area.setPlaceholderText("识别到的手语会依次累积到这里")
        text_layout.addWidget(self.text_area, 1)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.speak_btn = QPushButton("播报文字")
        self.speak_btn.clicked.connect(self.speak_text)
        self.copy_btn = QPushButton("复制")
        self.copy_btn.setObjectName("Ghost")
        self.copy_btn.clicked.connect(self.copy_text)
        self.clear_text_btn = QPushButton("清空")
        self.clear_text_btn.setObjectName("Ghost")
        self.clear_text_btn.clicked.connect(self.text_area.clear)
        action_row.addWidget(self.speak_btn)
        action_row.addWidget(self.copy_btn)
        action_row.addWidget(self.clear_text_btn)
        text_layout.addLayout(action_row)
        right_column.addWidget(text_card, 1)

        body.addLayout(right_column, 2)
        outer.addLayout(body, 5)

        # ---------- 底部：识别记录 ----------
        record_hint = QLabel("双击单元格可修正类别")
        record_hint.setObjectName("Hint")
        record_card, record_layout = self.create_card("识别记录", record_hint)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "手势类别", "置信度", "图片", "识别时间"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(180)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        header_view = self.table.horizontalHeader()
        header_view.setHighlightSections(False)
        header_view.setSectionResizeMode(3, QHeaderView.Stretch)
        header_view.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.doubleClicked.connect(self.on_table_double_click)
        record_layout.addWidget(self.table, 1)

        record_btns = QHBoxLayout()
        record_btns.setSpacing(10)
        self.refresh_btn = QPushButton("刷新记录")
        self.refresh_btn.clicked.connect(self.refresh_records)
        self.fix_btn = QPushButton("修正类别")
        self.fix_btn.setObjectName("Ghost")
        self.fix_btn.clicked.connect(self.fix_selected_record)
        self.delete_btn = QPushButton("删除选中")
        self.delete_btn.setObjectName("Danger")
        self.delete_btn.clicked.connect(self.delete_selected_record)
        record_btns.addWidget(self.refresh_btn)
        record_btns.addWidget(self.fix_btn)
        record_btns.addWidget(self.delete_btn)
        record_btns.addStretch(1)
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("Hint")
        record_btns.addWidget(self.status_label)
        record_layout.addLayout(record_btns)

        outer.addWidget(record_card, 3)
        self.setStyleSheet(APP_STYLE)

    # ----------------------------- 模型与接口 -----------------------------
    def load_models(self):
        """从 /models 拉取可用模型；接口不可用时退化为本地默认值。"""
        models_info = None
        try:
            resp = requests.get("%s/models" % self.api_base, timeout=5)
            if resp.status_code == 200:
                models_info = resp.json().get("models", [])
        except requests.RequestException:
            models_info = None

        self.model_combo.clear()
        if models_info:
            for item in models_info:
                label = item.get("name", item.get("key"))
                if not item.get("available", False):
                    label += "（权重缺失）"
                self.model_combo.addItem(label, item.get("key"))
            self.set_status_pill("已连接 · %d 个模型" % len(models_info), "ok")
            self.status_label.setText("已连接后端，可选模型 %d 个" % len(models_info))
        else:
            self.model_combo.addItem("ResNet18", "resnet18")
            self.model_combo.addItem("AlexNet", "alexnet")
            self.set_status_pill("后端未连接", "bad")
            self.status_label.setText("后端未连接，请先启动 uvicorn（端口 8000）")

    def current_model(self):
        return self.model_combo.currentData() or "resnet18"

    def on_api_changed(self):
        self.api_base = self.api_edit.text().strip().rstrip("/") or DEFAULT_API
        self.api_edit.setText(self.api_base)
        self.load_models()

    def on_speak_toggle(self):
        enabled = self.speak_check.isChecked()
        self.speak_check.setText("语音播报：开" if enabled else "语音播报：关")

    # ----------------------------- 摄像头与实时预览 -----------------------------
    def toggle_camera(self):
        if self.cap is not None:
            self.stop_camera()
            return

        capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            QMessageBox.warning(self, "摄像头不可用", "未检测到可用摄像头，可改用「选择图片识别」。")
            self.clear_preview("未检测到摄像头\n可点击「选择图片识别」按钮")
            return

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap = capture
        self._fps_start = time.monotonic()
        self._fps_frames = 0
        self.preview_timer.start(33)
        self.camera_btn.setText("关闭摄像头")
        self.recognize_btn.setEnabled(True)
        self.status_label.setText("摄像头已开启，实时视频流播放中")

    def stop_camera(self):
        self.stop_recognize()
        self.preview_timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.clear_preview("摄像头已关闭\n点击「开启摄像头」重新开始实时预览")
        self.camera_btn.setText("开启摄像头")
        self.recognize_btn.setEnabled(False)
        self.status_label.setText("摄像头已关闭")

    def clear_preview(self, text):
        self.preview_label.clear()
        self.preview_label.setText(text)

    def update_preview(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            return
        self.render_frame(frame)

    @staticmethod
    def frame_to_qimage(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
        return image.copy()

    def take_fps(self):
        """按 1 秒窗口统计真实预览帧率。"""
        self._fps_frames += 1
        now = time.monotonic()
        elapsed = now - self._fps_start
        if elapsed >= 1.0:
            self._fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_start = now
        return self._fps

    def render_frame(self, frame):
        """把一帧画到预览区：等比缩放居中 + HUD 叠加（实时徽标/FPS/取景框/手势条）。"""
        if self.mirror_check.isChecked():
            frame = cv2.flip(frame, 1)

        self.take_fps()
        image = self.frame_to_qimage(frame)
        target = self.preview_label.size()
        width = max(target.width(), 480)
        height = max(target.height(), 300)

        canvas = QPixmap(width, height)
        canvas.fill(QColor("#0b0e17"))
        scaled = QPixmap.fromImage(image).scaled(
            width, height, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        offset_x = (width - scaled.width()) // 2
        offset_y = (height - scaled.height()) // 2

        painter = QPainter(canvas)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        painter.drawPixmap(offset_x, offset_y, scaled)
        self.draw_hud(painter, offset_x, offset_y, scaled.width(), scaled.height())
        painter.end()

        self.preview_label.setPixmap(canvas)

    def draw_hud(self, painter, ox, oy, video_w, video_h):
        margin = 16
        corner_len = 24
        pen = QPen(QColor(255, 255, 255, 80))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        left, top = ox + margin, oy + margin
        right, bottom = ox + video_w - margin, oy + video_h - margin
        # 四角取景框
        for sx, sy in ((left, top), (right, top), (left, bottom), (right, bottom)):
            hx = 1 if sx == left else -1
            vy = 1 if sy == top else -1
            painter.drawLine(int(sx), int(sy), int(sx + hx * corner_len), int(sy))
            painter.drawLine(int(sx), int(sy), int(sx), int(sy + vy * corner_len))

        # 左上「实时」徽标
        badge = QRectF(left, top + 8, 76, 26)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(229, 72, 77, 230))
        painter.drawRoundedRect(badge, 13, 13)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QRectF(left + 11, top + 17, 8, 8))
        painter.setPen(QColor("#ffffff"))
        painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        painter.drawText(badge.adjusted(24, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, "实时")

        # 右上 FPS
        fps_text = "%.0f FPS" % self._fps
        painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        metrics = painter.fontMetrics()
        fps_rect = QRectF(right - metrics.width(fps_text) - 24, top + 8,
                          metrics.width(fps_text) + 24, 26)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(10, 14, 26, 170))
        painter.drawRoundedRect(fps_rect, 13, 13)
        painter.setPen(QColor(210, 225, 255))
        painter.drawText(fps_rect, Qt.AlignCenter, fps_text)

        # 底部信息条：当前手势 + 置信度
        bar_height = 56
        bar = QRectF(ox, oy + video_h - bar_height, video_w, bar_height)
        gradient = QLinearGradient(bar.topLeft(), bar.topRight())
        gradient.setColorAt(0.0, QColor(8, 11, 22, 225))
        gradient.setColorAt(1.0, QColor(8, 11, 22, 110))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(gradient))
        painter.drawRect(bar)

        name = self.current_gesture or "等待识别…"
        painter.setPen(QColor("#ffffff"))
        painter.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        painter.drawText(bar.adjusted(16, 0, -110, 0), Qt.AlignVCenter | Qt.AlignLeft, name)

        conf_text = ("%.1f%%" % (self.current_confidence * 100)) if self.current_gesture else "--"
        painter.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
        color = QColor("#5ce6a0") if self.current_confidence >= 0.6 else QColor("#ffd166")
        painter.setPen(color)
        conf_rect = QRectF(bar.right() - 120, bar.top(), 104, bar.height())
        painter.drawText(conf_rect, Qt.AlignVCenter | Qt.AlignRight, conf_text)

    def show_frame(self, frame):
        """单张图片/抓帧也走同一套 HUD 渲染，保证视觉一致。"""
        self.render_frame(frame)

    def toggle_recognize(self):
        if self.predict_timer.isActive():
            self.stop_recognize()
        else:
            self.predict_timer.start(self.interval_ms)
            self.recognize_btn.setText("停止识别")
            self.recognize_btn.setObjectName("OnAir")
            self.recognize_btn.style().unpolish(self.recognize_btn)
            self.recognize_btn.style().polish(self.recognize_btn)
            self.status_label.setText("正在识别（模型：%s）" % self.model_combo.currentText())

    def stop_recognize(self):
        self.predict_timer.stop()
        self.recognize_btn.setText("开始识别")
        self.recognize_btn.setObjectName("Ghost")
        self.recognize_btn.style().unpolish(self.recognize_btn)
        self.recognize_btn.style().polish(self.recognize_btn)

    def capture_and_predict(self):
        if self.cap is None or self.worker is not None:
            return
        ok, frame = self.cap.read()
        if not ok:
            return
        self.render_frame(frame)
        self.send_frame(frame)

    def send_frame(self, frame):
        if self.worker is not None:
            return
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return
        worker = PredictWorker(self.api_base, self.current_model(), buffer.tobytes())
        worker.ok.connect(self.on_predict_ok)
        worker.failed.connect(self.on_predict_failed)
        worker.finished.connect(self.on_worker_finished)
        self.worker = worker
        worker.start()

    def on_worker_finished(self):
        """识别线程结束后释放引用，避免长时间运行累积线程对象。"""
        self.worker = None

    def pick_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择手势图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if not path:
            return
        frame = self.read_image(path)
        if frame is None:
            QMessageBox.warning(self, "读取失败", "图片无法读取，请换一张 jpg/png 图片。")
            return
        self.render_frame(frame)
        self.send_frame(frame)

    @staticmethod
    def read_image(path):
        """用 np.fromfile + imdecode 读图，兼容包含中文的路径。"""
        try:
            buffer = np.fromfile(path, dtype=np.uint8)
        except OSError:
            return None
        if buffer.size == 0:
            return None
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    def on_predict_ok(self, record):
        name = record.get("gesture_name", "—")
        confidence = float(record.get("confidence", 0.0))

        self.current_gesture = name
        self.current_confidence = confidence
        self.gesture_label.setText(name)
        self.conf_label.setText("%.2f%%" % (confidence * 100))
        self.conf_bar.setValue(int(round(confidence * 100)))
        self.set_status_pill("识别中 · %s" % self.model_combo.currentText(), "ok")
        self.status_label.setText("识别成功：%s（%s）" % (name, self.model_combo.currentText()))

        if name != self.last_gesture and confidence >= 0.5:
            self.text_area.append(name)
            self.last_gesture = name
            self.recent_gestures.append(name)
            self.recent_gestures = self.recent_gestures[-8:]
            self.chips_label.setText("最近识别：" + " · ".join(self.recent_gestures))
            if self.speak_check.isChecked():
                now = time.time()
                if now - self.last_speak_ts > 1.5:
                    self.last_speak_ts = now
                    self.speaker.say(name)

        self.prepend_record(record)

    def on_predict_failed(self, message):
        self.status_label.setText(message)
        if "接口请求失败" in message:
            self.set_status_pill("后端未连接", "bad")

    # ----------------------------- 语音与文字 -----------------------------
    def speak_text(self):
        text = self.text_area.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "没有内容", "翻译文字为空，先识别几次手语吧。")
            return
        self.speaker.say(text)
        self.status_label.setText("正在播报翻译文字")

    def copy_text(self):
        text = self.text_area.toPlainText().strip()
        if text:
            QApplication.clipboard().setText(text)
            self.status_label.setText("翻译文字已复制到剪贴板")

    # ----------------------------- 记录表格 -----------------------------
    def make_item(self, text):
        item = QTableWidgetItem(str(text))
        item.setTextAlignment(Qt.AlignCenter)
        return item

    def record_to_row(self, record):
        return [
            self.make_item(record.get("id", "")),
            self.make_item(record.get("gesture_name", "")),
            self.make_item("%.2f%%" % (float(record.get("confidence", 0)) * 100)),
            self.make_item(record.get("image_name") or "-"),
            self.make_item((record.get("created_at") or "").replace("T", " ")[:19]),
        ]

    def prepend_record(self, record):
        self.table.insertRow(0)
        for column, item in enumerate(self.record_to_row(record)):
            self.table.setItem(0, column, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)

    def refresh_records(self):
        try:
            resp = requests.get("%s/records" % self.api_base, params={"limit": 100}, timeout=8)
            resp.raise_for_status()
            records = resp.json()
        except (requests.RequestException, ValueError) as e:
            self.status_label.setText("记录读取失败：%s" % e)
            return

        self.table.setRowCount(0)
        for record in records:
            row = self.table.rowCount()
            self.table.insertRow(row)
            for column, item in enumerate(self.record_to_row(record)):
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.status_label.setText("已加载 %d 条识别记录" % len(records))

    def selected_record_id(self):
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        if item is None:
            return None
        try:
            return int(item.text())
        except ValueError:
            return None

    def on_table_double_click(self, index):
        self.fix_selected_record()

    def fix_selected_record(self):
        record_id = self.selected_record_id()
        if record_id is None:
            QMessageBox.information(self, "未选中", "请先在表格里选中一行记录。")
            return

        row = self.table.currentRow()
        current = self.table.item(row, 1).text() if self.table.item(row, 1) else GESTURE_OPTIONS[0]
        gesture, ok = QInputDialog.getItem(
            self, "修正类别", "选择正确的手势类别：", GESTURE_OPTIONS,
            GESTURE_OPTIONS.index(current) if current in GESTURE_OPTIONS else 0, False,
        )
        if not ok or not gesture:
            return

        confidence = 1.0
        try:
            resp = requests.put(
                "%s/records/%d" % (self.api_base, record_id),
                json={"gesture_name": gesture, "confidence": confidence},
                timeout=8,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            QMessageBox.warning(self, "修正失败", str(e))
            return

        self.table.item(row, 1).setText(gesture)
        self.table.item(row, 2).setText("%.2f%%" % (confidence * 100))
        self.status_label.setText("记录 #%d 已修正为 %s" % (record_id, gesture))

    def delete_selected_record(self):
        record_id = self.selected_record_id()
        if record_id is None:
            QMessageBox.information(self, "未选中", "请先在表格里选中一行记录。")
            return
        if QMessageBox.question(self, "确认删除", "确定删除记录 #%d 吗？" % record_id) != QMessageBox.Yes:
            return
        try:
            resp = requests.delete("%s/records/%d" % (self.api_base, record_id), timeout=8)
            resp.raise_for_status()
        except requests.RequestException as e:
            QMessageBox.warning(self, "删除失败", str(e))
            return
        self.table.removeRow(self.table.currentRow())
        self.status_label.setText("记录 #%d 已删除" % record_id)

    # ----------------------------- 关闭清理 -----------------------------
    def closeEvent(self, event):
        self.preview_timer.stop()
        self.predict_timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        super(MainWindow, self).closeEvent(event)


def parse_args():
    parser = argparse.ArgumentParser(description="手语识别系统桌面客户端")
    parser.add_argument("--api", default=DEFAULT_API, help="FastAPI 服务地址")
    parser.add_argument("--interval", type=int, default=800, help="识别间隔（毫秒）")
    return parser.parse_args()


def main():
    args = parse_args()
    app = QApplication(sys.argv)
    app.setApplicationName("手语识别系统")
    window = MainWindow(api_base=args.api, interval_ms=args.interval)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

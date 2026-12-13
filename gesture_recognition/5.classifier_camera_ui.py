# -*- coding: utf-8 -*-
"""
⑤ 图形界面版手势分类器（支持摄像头实时识别）

用法（必须在 gesture_recognition/ 目录下运行）：
    python 5.classifier_camera_ui.py

默认账号：admin / 123456  或  user / 123456
模型路径：./models/gesture_classification_model.pth

线程模型：
    子线程只负责从摄像头读帧并塞进队列（maxsize=1，优先最新帧）；
    主线程通过 root.after() 定时刷新界面，禁止子线程直接操作 Tk 控件。
"""

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk

MODEL_PATH = './models/gesture_classification_model.pth'
USER_FILE = './user_info.txt'
IMG_SIZE = 128
FALLBACK_CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']

VIDEO_W, VIDEO_H = 480, 360


class GestureCNN(nn.Module):
    """ResNet18 迁移学习版本：ImageNet 预训练骨干 + 手势分类头。

    结构与 3/4/5/6/7 完全一致，改结构必须同步改五个文件；
    界面、蒸馏加载权重时传 pretrained=False，避免重复下载预训练参数。
    """

    def __init__(self, num_classes=5, pretrained=False):
        super(GestureCNN, self).__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_users(path=USER_FILE):
    users = {}
    if not os.path.exists(path):
        print('未找到账号文件 %s，使用默认账号 admin/123456' % path)
        return {'admin': '123456', 'user': '123456'}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            for sep in ('/', ':', ',', '，', ' ', '\t'):
                if sep in line:
                    name, pwd = line.split(sep, 1)
                    users[name.strip()] = pwd.strip()
                    break
    return users


class CameraClassifierUI(object):
    def __init__(self, root):
        self.root = root
        self.root.title('手势图像分类系统 - 摄像头实时识别')
        self.root.geometry('560x720')
        self.root.resizable(False, False)
        self.root.protocol('WM_DELETE_WINDOW', self.on_closing)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = list(FALLBACK_CLASS_NAMES)
        self.model = self.load_model()

        self.cap = None
        self.capture_thread = None
        self.capturing = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.last_frame = None
        self.after_id = None

        # 实时预测参数：每隔 PREDICT_INTERVAL 秒对最新画面推理一次
        self.PREDICT_INTERVAL = 0.3
        self.last_predict_time = 0.0

        self.build_widgets()

    # ---------------------------------------------------------------- 模型
    def load_model(self):
        if not os.path.exists(MODEL_PATH):
            print('未找到模型文件！仍可运行界面，但无法预测。请先运行 3.train_cnn.py')
            return None
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)

        self.class_names = checkpoint.get('class_names', FALLBACK_CLASS_NAMES)
        model = GestureCNN(num_classes=len(self.class_names), pretrained=False).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print('模型加载成功，类别：%s' % self.class_names)
        return model

    # ---------------------------------------------------------------- 界面
    def build_widgets(self):
        tk.Label(self.root, text='🤚 摄像头手势识别', font=('微软雅黑', 18, 'bold')).pack(pady=10)

        video_frame = tk.Frame(self.root, width=VIDEO_W, height=VIDEO_H, bg='black',
                               relief='groove', bd=2)
        video_frame.pack(pady=6)
        video_frame.pack_propagate(False)
        self.video_label = tk.Label(video_frame, text='摄像头未打开', fg='white', bg='black',
                                    font=('微软雅黑', 12))
        self.video_label.pack(expand=True, fill='both')

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=8)
        tk.Button(btn_frame, text='打开摄像头', width=12, font=('微软雅黑', 11),
                  command=self.open_camera).pack(side='left', padx=6)
        tk.Button(btn_frame, text='拍照预测', width=12, font=('微软雅黑', 11),
                  command=self.predict_frame).pack(side='left', padx=6)
        tk.Button(btn_frame, text='关闭摄像头', width=12, font=('微软雅黑', 11),
                  command=self.close_camera).pack(side='left', padx=6)

        self.realtime_var = tk.BooleanVar(value=True)
        tk.Checkbutton(self.root, text='实时预测（每 %.1f 秒自动识别一次）' % self.PREDICT_INTERVAL,
                       variable=self.realtime_var, font=('微软雅黑', 10)).pack()

        self.result_var = tk.StringVar(value='预测结果：--')
        self.result_label = tk.Label(self.root, textvariable=self.result_var,
                                     font=('微软雅黑', 16, 'bold'), fg='#0066cc')
        self.result_label.pack(pady=12)

        self.hint_var = tk.StringVar(value='提示：光线充足、手部占画面主要区域、背景尽量简单')
        tk.Label(self.root, textvariable=self.hint_var, font=('微软雅黑', 9),
                 fg='#888888').pack()

    # ---------------------------------------------------------------- 摄像头
    def open_camera(self):
        if self.capturing:
            return
        # Windows 下优先使用 DSHOW 后端，打开更快更稳定
        if hasattr(cv2, 'CAP_DSHOW'):
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(0)
        else:
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            messagebox.showerror('错误', '无法打开摄像头\n请检查摄像头是否被占用或系统相机权限')
            self.cap = None
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_H)
        # 预热：丢弃前几帧，避免第一帧全黑或曝光不足
        for _ in range(5):
            self.cap.read()

        self.capturing = True
        self.last_predict_time = 0.0      # 打开后第一帧立即出结果
        self.capture_thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.capture_thread.start()
        self.refresh_frame()

    def capture_loop(self):
        while self.capturing and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                continue
            # 队列满时丢弃旧帧，保证界面拿到的是最新画面
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    def refresh_frame(self):
        if not self.capturing:
            return
        try:
            frame = self.frame_queue.get_nowait()
            self.last_frame = frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      # OpenCV 是 BGR，Tk 需要 RGB
            image = Image.fromarray(rgb)
            image.thumbnail((VIDEO_W - 4, VIDEO_H - 4))
            photo = ImageTk.PhotoImage(image)
            self.video_label.config(image=photo, text='')
            self.video_label.photo = photo

            # 实时预测：按固定间隔对最新帧推理，避免每帧都算拖慢画面
            if self.realtime_var.get() and self.model is not None:
                now = time.time()
                if now - self.last_predict_time >= self.PREDICT_INTERVAL:
                    self.last_predict_time = now
                    self._predict_pil(Image.fromarray(rgb))
        except queue.Empty:
            pass
        self.after_id = self.root.after(30, self.refresh_frame)

    def close_camera(self):
        self.capturing = False
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None
        if self.cap is not None:
            self.cap.release()          # 必须显式释放，否则下次打不开
            self.cap = None
        # 清空队列里残留的帧
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        self.last_frame = None
        self.video_label.config(image='', text='摄像头未打开')
        self.video_label.photo = None

    # ---------------------------------------------------------------- 预测
    def _predict_pil(self, image):
        """对一帧 PIL 图像推理并刷新界面，返回 (类别名, 置信度)。"""
        tensor = val_transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu()
        confidence, index = torch.max(probs, 0)
        name = self.class_names[index.item()]
        conf = confidence.item()

        self.result_var.set('预测结果：%s   置信度：%.2f%%' % (name, conf * 100))
        self.result_label.config(fg='#008800' if conf >= 0.5 else '#cc6600')
        return name, conf

    def predict_frame(self):
        if not self.capturing or self.last_frame is None:
            messagebox.showwarning('提示', '请先打开摄像头，让手势出现在画面中')
            return
        if self.model is None:
            messagebox.showerror('错误', '未找到模型文件！\n请先运行 3.train_cnn.py 训练模型')
            return

        rgb = cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2RGB)
        name, conf = self._predict_pil(Image.fromarray(rgb))
        print('拍照预测：%s | 置信度 %.2f%%' % (name, conf * 100))

    def on_closing(self):
        self.close_camera()
        self.root.destroy()


def show_login():
    users = load_users()
    login = tk.Tk()
    login.title('手势图像分类系统 - 登录')
    login.geometry('380x240')
    login.resizable(False, False)

    tk.Label(login, text='手势图像分类系统', font=('微软雅黑', 16, 'bold')).pack(pady=18)

    form = tk.Frame(login)
    form.pack()
    tk.Label(form, text='用户名：', font=('微软雅黑', 11)).grid(row=0, column=0, pady=6, sticky='e')
    tk.Label(form, text='密　码：', font=('微软雅黑', 11)).grid(row=1, column=0, pady=6, sticky='e')
    user_var = tk.StringVar(value='admin')
    pwd_var = tk.StringVar()
    tk.Entry(form, textvariable=user_var, width=20, font=('微软雅黑', 11)).grid(row=0, column=1)
    pwd_entry = tk.Entry(form, textvariable=pwd_var, width=20, show='*', font=('微软雅黑', 11))
    pwd_entry.grid(row=1, column=1)

    state = {'logged_in': False}

    def do_login(event=None):
        username = user_var.get().strip()
        password = pwd_var.get().strip()
        if username in users and users[username] == password:
            state['logged_in'] = True
            login.destroy()
        else:
            messagebox.showerror('登录失败', '用户名或密码错误', parent=login)
            pwd_var.set('')

    tk.Button(login, text='登 录', width=14, font=('微软雅黑', 11),
              command=do_login).pack(pady=16)
    login.bind('<Return>', do_login)
    pwd_entry.focus_set()
    login.mainloop()

    if state['logged_in']:
        main_root = tk.Tk()
        CameraClassifierUI(main_root)
        main_root.mainloop()


if __name__ == '__main__':
    show_login()

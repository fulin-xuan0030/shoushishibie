# -*- coding: utf-8 -*-
"""
⑦ 集成预测界面（教师 + 学生，支持本地图片与摄像头）

用法（必须在 gesture_recognition/ 目录下运行）：
    python 7.distillation_predictor.py

默认账号：admin / 123456  或  user / 123456
模型路径：./models/gesture_classification_model.pth   教师
          ./models/distilled_gesture_model.pth        学生

集成策略：教师与学生 logits 取平均后再 softmax（不是概率平均）。
"""

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from PIL import Image, ImageTk

TEACHER_PATH = './models/gesture_classification_model.pth'
STUDENT_PATH = './models/distilled_gesture_model.pth'
USER_FILE = './user_info.txt'
TEST_DIR = './gesture_images_split_v4/test'

IMG_SIZE = 128
FALLBACK_CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
VIDEO_W, VIDEO_H = 420, 315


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


def load_model(path, device):
    """加载模型，返回 (model, class_names, 原始 checkpoint)；文件不存在返回 (None, None, None)。"""
    if not os.path.exists(path):
        print('未找到模型文件：%s' % path)
        return None, None, None
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    class_names = checkpoint.get('class_names', FALLBACK_CLASS_NAMES)
    model = GestureCNN(num_classes=len(class_names), pretrained=False).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, class_names, checkpoint


def evaluate_ensemble_accuracy(teacher, student, test_dir=TEST_DIR, device=None):
    """评估教师 / 学生 / 集成三种模式在测试集上的准确率（默认未挂按钮，需要时可自行调用）。"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not os.path.isdir(test_dir):
        print('未找到测试集目录：%s' % test_dir)
        return None

    dataset = datasets.ImageFolder(test_dir, transform=val_transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    teacher.eval()
    student.eval()
    correct_t = correct_s = correct_e = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits_t = teacher(images)
            logits_s = student(images)
            logits_e = (logits_t + logits_s) / 2.0
            correct_t += (logits_t.argmax(1) == labels).sum().item()
            correct_s += (logits_s.argmax(1) == labels).sum().item()
            correct_e += (logits_e.argmax(1) == labels).sum().item()

    total = len(dataset)
    result = {'teacher': correct_t / total, 'student': correct_s / total, 'ensemble': correct_e / total}
    print('测试集准确率 —— 教师：%.2f%% | 学生：%.2f%% | 集成：%.2f%%'
          % (result['teacher'] * 100, result['student'] * 100, result['ensemble'] * 100))
    return result


class EnsemblePredictorUI(object):
    def __init__(self, root):
        self.root = root
        self.root.title('手势图像分类系统 - 教师/学生集成预测')
        self.root.geometry('600x780')
        self.root.resizable(False, False)
        self.root.protocol('WM_DELETE_WINDOW', self.on_closing)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_path = None
        self.last_frame = None
        self.cap = None
        self.capturing = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.after_id = None

        # 实时预测参数：摄像头打开后每隔 PREDICT_INTERVAL 秒自动预测一次
        self.PREDICT_INTERVAL = 0.5
        self.last_predict_time = 0.0

        self.teacher, teacher_classes, teacher_ckpt = load_model(TEACHER_PATH, self.device)
        self.student, student_classes, student_ckpt = load_model(STUDENT_PATH, self.device)
        self.class_names = teacher_classes or student_classes or list(FALLBACK_CLASS_NAMES)

        # 类别一致性校验：类别数、类别顺序必须完全相同，否则索引会对不上
        if teacher_classes and student_classes and teacher_classes != student_classes:
            messagebox.showerror('模型不匹配',
                                 '教师模型与学生模型的类别不一致！\n教师：%s\n学生：%s'
                                 % (teacher_classes, student_classes))
            print('⚠️ 教师与学生类别不一致，请重新训练学生模型')
            self.student = None

        if self.teacher is not None:
            acc = teacher_ckpt.get('final_accuracy')
            print('教师模型加载成功%s' % ('，测试集准确率 %.2f%%' % (acc * 100) if acc else ''))
        else:
            print('未找到教师模型 %s' % TEACHER_PATH)
        if self.student is not None:
            acc = student_ckpt.get('student_accuracy')
            print('学生模型加载成功%s' % ('，测试集准确率 %.2f%%' % (acc * 100) if acc else ''))
        else:
            print('未找到学生模型 %s' % STUDENT_PATH)
        print('类别顺序：%s' % self.class_names)

        self.build_widgets()

    # ---------------------------------------------------------------- 界面
    def build_widgets(self):
        tk.Label(self.root, text='🤚 教师 / 学生 / 集成预测', font=('微软雅黑', 17, 'bold')).pack(pady=10)

        # 模式选择
        mode_frame = tk.LabelFrame(self.root, text='预测模式', font=('微软雅黑', 10), padx=10, pady=6)
        mode_frame.pack(fill='x', padx=20)

        self.mode_var = tk.StringVar(value='ensemble')
        tk.Radiobutton(mode_frame, text='单模型', variable=self.mode_var, value='single',
                       font=('微软雅黑', 10)).grid(row=0, column=0, sticky='w')
        self.single_var = tk.StringVar(value='teacher')
        tk.Radiobutton(mode_frame, text='教师', variable=self.single_var, value='teacher',
                       font=('微软雅黑', 10)).grid(row=0, column=1, padx=(10, 4))
        tk.Radiobutton(mode_frame, text='学生', variable=self.single_var, value='student',
                       font=('微软雅黑', 10)).grid(row=0, column=2)
        tk.Radiobutton(mode_frame, text='集成模型（教师+学生 logits 平均）', variable=self.mode_var,
                       value='ensemble', font=('微软雅黑', 10)).grid(row=1, column=0, columnspan=3,
                                                                    sticky='w', pady=(6, 0))

        # 图像显示区
        image_frame = tk.Frame(self.root, width=VIDEO_W, height=VIDEO_H, bg='black',
                               relief='groove', bd=2)
        image_frame.pack(pady=8)
        image_frame.pack_propagate(False)
        self.image_label = tk.Label(image_frame, text='请选择图片或打开摄像头', fg='white',
                                    bg='black', font=('微软雅黑', 11))
        self.image_label.pack(expand=True, fill='both')

        self.source_var = tk.StringVar(value='图像来源：未选择')
        tk.Label(self.root, textvariable=self.source_var, font=('微软雅黑', 9),
                 fg='#666666', wraplength=540).pack(pady=2)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=8)
        tk.Button(btn_frame, text='选择本地图片', width=13, font=('微软雅黑', 10),
                  command=self.choose_image).pack(side='left', padx=4)
        tk.Button(btn_frame, text='打开摄像头', width=13, font=('微软雅黑', 10),
                  command=self.open_camera).pack(side='left', padx=4)
        tk.Button(btn_frame, text='关闭摄像头', width=13, font=('微软雅黑', 10),
                  command=self.close_camera).pack(side='left', padx=4)
        tk.Button(btn_frame, text='执行预测', width=13, font=('微软雅黑', 10, 'bold'),
                  command=self.predict).pack(side='left', padx=4)
        # 需要评估三种模式在测试集上的整体准确率时，取消下面这行注释即可增加按钮：
        # tk.Button(btn_frame, text='评估集成准确率', width=13, font=('微软雅黑', 10),
        #           command=self.evaluate_ensemble).pack(side='left', padx=4)

        self.realtime_var = tk.BooleanVar(value=True)
        tk.Checkbutton(self.root, text='实时预测（每 %.1f 秒自动识别一次）' % self.PREDICT_INTERVAL,
                       variable=self.realtime_var, font=('微软雅黑', 10)).pack()

        self.result_var = tk.StringVar(value='预测结果：--')
        self.result_label = tk.Label(self.root, textvariable=self.result_var,
                                     font=('微软雅黑', 16, 'bold'), fg='#0066cc')
        self.result_label.pack(pady=14)
        self.detail_var = tk.StringVar(value='')
        tk.Label(self.root, textvariable=self.detail_var, font=('微软雅黑', 10),
                 fg='#333333').pack()

    # ---------------------------------------------------------------- 图片来源
    def choose_image(self):
        path = filedialog.askopenfilename(
            title='选择手势图片',
            filetypes=[('图片文件', '*.jpg *.jpeg *.png *.bmp *.webp'), ('所有文件', '*.*')])
        if not path:
            return
        self.image_path = path
        self.source_var.set('图像来源：%s' % os.path.basename(path))

        image = Image.open(path).convert('RGB')
        image.thumbnail((VIDEO_W - 4, VIDEO_H - 4))
        photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=photo, text='')
        self.image_label.photo = photo
        self.result_var.set('预测结果：--')
        self.detail_var.set('')

    def open_camera(self):
        if self.capturing:
            return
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
        for _ in range(5):
            self.cap.read()

        self.image_path = None
        self.capturing = True
        self.last_predict_time = 0.0      # 打开后第一帧立即出结果
        self.source_var.set('图像来源：摄像头实时画面')
        threading.Thread(target=self.capture_loop, daemon=True).start()
        self.refresh_frame()

    def capture_loop(self):
        while self.capturing and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                continue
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
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.thumbnail((VIDEO_W - 4, VIDEO_H - 4))
            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo, text='')
            self.image_label.photo = photo

            # 实时预测：按固定间隔对最新帧推理，避免拖慢画面刷新
            if self.realtime_var.get():
                now = time.time()
                if now - self.last_predict_time >= self.PREDICT_INTERVAL:
                    self.last_predict_time = now
                    self.predict(silent=True)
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
            self.cap.release()
            self.cap = None
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        self.last_frame = None
        self.image_label.config(image='', text='请选择图片或打开摄像头')
        self.image_label.photo = None

    # ---------------------------------------------------------------- 预测
    def predict(self, silent=False):
        # 一个按钮兼容本地图片 / 摄像头帧：摄像头优先使用最新帧
        # silent=True 时由实时预测调用：不弹窗、不刷控制台日志
        if self.capturing and self.last_frame is not None:
            rgb = cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
        elif self.image_path is not None:
            image = Image.open(self.image_path).convert('RGB')
        else:
            if not silent:
                messagebox.showwarning('提示', '请先选择本地图片，或打开摄像头')
            return

        tensor = val_transform(image).unsqueeze(0).to(self.device)
        mode = self.mode_var.get()
        single = self.single_var.get()

        with torch.no_grad():
            logits_teacher = self.teacher(tensor) if self.teacher is not None else None
            logits_student = self.student(tensor) if self.student is not None else None

            if mode == 'ensemble':
                if logits_teacher is None or logits_student is None:
                    if not silent:
                        messagebox.showerror('错误', '集成预测需要教师和学生两个模型文件都存在')
                    return
                logits = (logits_teacher + logits_student) / 2.0     # logits 平均，再 softmax
                mode_text = '集成模型'
            elif single == 'teacher':
                if logits_teacher is None:
                    if not silent:
                        messagebox.showerror('错误', '未找到教师模型文件')
                    return
                logits = logits_teacher
                mode_text = '教师模型'
            else:
                if logits_student is None:
                    if not silent:
                        messagebox.showerror('错误', '未找到学生模型文件\n请先运行 6.distillation_cnn.py')
                    return
                logits = logits_student
                mode_text = '学生模型'

            probs = torch.softmax(logits, dim=1)[0].cpu()

        confidence, index = torch.max(probs, 0)
        name = self.class_names[index.item()]
        conf = confidence.item()

        self.result_var.set('预测结果：%s' % name)
        self.result_label.config(fg='#008800' if conf >= 0.5 else '#cc6600')
        self.detail_var.set('模式：%s | 置信度：%.2f%%' % (mode_text, conf * 100))
        if not silent:
            print('[%s] 预测：%s | 置信度 %.2f%%' % (mode_text, name, conf * 100))

    def evaluate_ensemble(self):
        """按钮回调：在测试集上评估教师 / 学生 / 集成三种模式的准确率。"""
        if self.teacher is None or self.student is None:
            messagebox.showerror('错误', '需要教师和学生两个模型文件都存在')
            return
        result = evaluate_ensemble_accuracy(self.teacher, self.student, TEST_DIR, self.device)
        if result:
            messagebox.showinfo('集成准确率',
                                '教师模型：%.2f%%\n学生模型：%.2f%%\n集成模型：%.2f%%'
                                % (result['teacher'] * 100, result['student'] * 100,
                                   result['ensemble'] * 100))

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
        EnsemblePredictorUI(main_root)
        main_root.mainloop()


if __name__ == '__main__':
    show_login()

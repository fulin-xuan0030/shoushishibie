# -*- coding: utf-8 -*-
"""
④ 图形界面版手势分类器（本地图片）

用法（必须在 gesture_recognition/ 目录下运行）：
    python 4.classifier_ui.py

默认账号：admin / 123456  或  user / 123456
模型路径：./models/gesture_classification_model.pth
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk

MODEL_PATH = './models/gesture_classification_model.pth'
USER_FILE = './user_info.txt'
IMG_SIZE = 128
FALLBACK_CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']


# ----------------------------------------------------------------------------
# 网络结构（与 3/5/6/7 保持一致，修改必须同步）
# ----------------------------------------------------------------------------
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


# 推理预处理必须与训练时的 val_transform 完全一致
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_users(path=USER_FILE):
    """解析 user_info.txt，每行一个账号，支持 用户名/密码、用户名:密码 两种写法。"""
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


class GestureClassifierUI(object):
    def __init__(self, root):
        self.root = root
        self.root.title('手势图像分类系统 - 本地图片识别')
        self.root.geometry('560x660')
        self.root.resizable(False, False)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_path = None
        self.class_names = list(FALLBACK_CLASS_NAMES)
        self.model = self.load_model()

        self.build_widgets()

    # ---------------------------------------------------------------- 模型
    def load_model(self):
        if not os.path.exists(MODEL_PATH):
            print('未找到模型文件！仍可运行界面，但无法预测。请先运行 3.train_cnn.py')
            return None
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
        except TypeError:      # 兼容旧版本 torch 不支持 weights_only 参数
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)

        self.class_names = checkpoint.get('class_names', FALLBACK_CLASS_NAMES)
        model = GestureCNN(num_classes=len(self.class_names), pretrained=False).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        acc = checkpoint.get('final_accuracy')
        print('模型加载成功，类别：%s' % self.class_names)
        if acc is not None:
            print('模型记录的测试集准确率：%.2f%%' % (acc * 100))
        return model

    # ---------------------------------------------------------------- 界面
    def build_widgets(self):
        tk.Label(self.root, text='🤚 手势图像分类', font=('微软雅黑', 18, 'bold')).pack(pady=12)

        # 图片显示区：固定大小，pack_propagate(False) 防止被内容撑开
        image_frame = tk.Frame(self.root, width=340, height=340, bg='#f0f0f0',
                               relief='groove', bd=2)
        image_frame.pack(pady=8)
        image_frame.pack_propagate(False)
        self.image_label = tk.Label(image_frame, text='请选择一张手势图片', bg='#f0f0f0',
                                    font=('微软雅黑', 11), fg='#888888')
        self.image_label.pack(expand=True, fill='both')

        self.path_var = tk.StringVar(value='未选择图片')
        tk.Label(self.root, textvariable=self.path_var, font=('微软雅黑', 9),
                 fg='#666666', wraplength=520).pack(pady=4)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text='选择手势图片', width=16, font=('微软雅黑', 11),
                  command=self.choose_image).pack(side='left', padx=10)
        tk.Button(btn_frame, text='开始预测', width=16, font=('微软雅黑', 11),
                  command=self.predict).pack(side='left', padx=10)

        self.result_var = tk.StringVar(value='预测结果：--')
        self.result_label = tk.Label(self.root, textvariable=self.result_var,
                                     font=('微软雅黑', 16, 'bold'), fg='#0066cc')
        self.result_label.pack(pady=14)

        self.confidence_var = tk.StringVar(value='')
        tk.Label(self.root, textvariable=self.confidence_var,
                 font=('微软雅黑', 11), fg='#333333').pack()

    def choose_image(self):
        path = filedialog.askopenfilename(
            title='选择手势图片',
            filetypes=[('图片文件', '*.jpg *.jpeg *.png *.bmp *.webp'), ('所有文件', '*.*')])
        if not path:
            return
        self.image_path = path
        self.path_var.set(os.path.basename(path))

        image = Image.open(path).convert('RGB')
        image.thumbnail((330, 330))
        photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=photo, text='')
        self.image_label.photo = photo      # 必须保留引用，否则图片被回收显示空白
        self.result_var.set('预测结果：--')
        self.confidence_var.set('')

    def predict(self):
        if self.image_path is None:
            messagebox.showwarning('提示', '请先选择一张手势图片')
            return
        if self.model is None:
            messagebox.showerror('错误', '未找到模型文件！\n请先运行 3.train_cnn.py 训练模型')
            return

        image = Image.open(self.image_path).convert('RGB')
        tensor = val_transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu()
        confidence, index = torch.max(probs, 0)
        name = self.class_names[index.item()]
        conf = confidence.item()

        self.result_var.set('预测结果：%s' % name)
        self.confidence_var.set('置信度：%.2f%%' % (conf * 100))
        self.result_label.config(fg='#008800' if conf >= 0.5 else '#cc6600')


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
        GestureClassifierUI(main_root)
        main_root.mainloop()


if __name__ == '__main__':
    show_login()

# -*- coding: utf-8 -*-
"""手势识别模型推理封装（支持 ResNet18 / AlexNet / MobileNetV3 和中国数字手语）。

各模型共用同一套 ImageNet 归一化的推理流程：

    ResNet18     -> D:\\shoushishibie\\gesture_recognition\\models\\gesture_classification_model.pth
    中国数字手语  -> D:\\shoushishibie\\gesture_recognition\\models\\csl_number_model.pth
    AlexNet      -> D:\\shoushishibie\\gesture_recognition\\models\\gesture_alexnet.pth
    MobileNetV3  -> D:\\shoushishibie\\gesture_recognition\\models\\gesture_mobilenetv3.pth

注意类别体系不同：ResNet18 / AlexNet 是「OK / 比心 / 拳头 / 手掌 / 竖大拇指」，
中国数字手语是「数字0」至「数字10」，MobileNetV3 是「石头 / 剪刀 / 布 / OK / 点赞」，
各自读 checkpoint 内的 class_names。

每个模型各自懒加载（第一次被调用时才读权重），互不影响。
"""

import os
import threading

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

GESTURE_ROOT = os.getenv("GESTURE_ROOT", r"D:\shoushishibie\gesture_recognition")

# 模型注册表：key 用于接口参数，其余用于展示与加载
MODEL_REGISTRY = {
    "resnet18": {
        "key": "resnet18",
        "name": "ResNet18",
        "arch": "resnet18",
        "path": os.getenv(
            "GESTURE_RESNET_PATH",
            os.path.join(GESTURE_ROOT, "models", "gesture_classification_model.pth"),
        ),
    },
    "csl_number": {
        "key": "csl_number",
        "name": "中国数字手语(0-10)",
        "arch": "resnet18",
        "path": os.getenv(
            "GESTURE_CSL_NUMBER_PATH",
            os.path.join(GESTURE_ROOT, "models", "csl_number_model.pth"),
        ),
    },
    "alexnet": {
        "key": "alexnet",
        "name": "AlexNet",
        "arch": "alexnet",
        "path": os.getenv(
            "GESTURE_ALEXNET_PATH",
            os.path.join(GESTURE_ROOT, "models", "gesture_alexnet.pth"),
        ),
    },
    "mobilenetv3": {
        "key": "mobilenetv3",
        "name": "MobileNetV3",
        "arch": "mobilenetv3",
        "path": os.getenv(
            "GESTURE_MOBILENET_PATH",
            os.path.join(GESTURE_ROOT, "models", "gesture_mobilenetv3.pth"),
        ),
    },
}

DEFAULT_MODEL = "resnet18"

IMG_SIZE = 128
FALLBACK_CLASS_NAMES = ["OK", "比心", "拳头", "手掌", "竖大拇指"]


def build_transform(img_size, center_crop=False):
    """推理预处理：尺寸取自各模型 checkpoint。

    resnet18 使用「短边缩放 + 中心裁剪」，与 15.train_gesture_improved.py 的
    验证/测试预处理保持一致；其余模型沿用「直接拉伸」。
    """
    if center_crop:
        steps = [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
        ]
    else:
        steps = [transforms.Resize((img_size, img_size))]
    steps.append(transforms.ToTensor())
    steps.append(
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    )
    return transforms.Compose(steps)


class GestureCNN(nn.Module):
    """ResNet18 迁移学习版本：ImageNet 预训练骨干 + 手势分类头。"""

    def __init__(self, num_classes=5):
        super(GestureCNN, self).__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class GestureAlexNet(nn.Module):
    """AlexNet 迁移学习版本，结构与 8.train_alexnet.py 中的 GestureAlexNet 一致。"""

    def __init__(self, num_classes=5):
        super(GestureAlexNet, self).__init__()
        self.backbone = models.alexnet(weights=None)
        in_features = self.backbone.classifier[6].in_features
        self.backbone.classifier[6] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


def build_mobilenetv3(num_classes=5):
    """MobileNetV3-Small 迁移学习版本，与 4.gesture_ui.py 中的 build_model 完全一致。

    注意：C 项目的 checkpoint 保存的就是 mobilenet_v3_small 本身的 state_dict
    （键名形如 features.0.0.weight），因此这里不能套 nn.Module 外壳，
    否则键名会多一层前缀，load_state_dict 会全部不匹配。
    """
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def build_network(arch, num_classes):
    """按骨干名称创建空网络（权重随后 load_state_dict 注入，不下载预训练参数）。"""
    if arch == "alexnet":
        return GestureAlexNet(num_classes=num_classes)
    if arch == "mobilenetv3":
        return build_mobilenetv3(num_classes=num_classes)
    return GestureCNN(num_classes=num_classes)


class GesturePredictor:
    """懒加载模型：第一次预测时才读权重，避免服务启动就等模型加载。"""

    def __init__(self, model_key=DEFAULT_MODEL):
        if model_key not in MODEL_REGISTRY:
            raise ValueError("不支持的模型：%s" % model_key)
        config = MODEL_REGISTRY[model_key]
        self.key = config["key"]
        self.name = config["name"]
        self.arch = config["arch"]
        self.model_path = config["path"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._class_names = list(FALLBACK_CLASS_NAMES)
        self._img_size = IMG_SIZE
        self._transform = build_transform(IMG_SIZE, self.arch == "resnet18")
        self._lock = threading.Lock()

    @property
    def available(self):
        return os.path.exists(self.model_path)

    def _ensure_model(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.available:
                raise FileNotFoundError(
                    "未找到 %s 模型权重文件：%s" % (self.name, self.model_path)
                )
            try:
                checkpoint = torch.load(
                    self.model_path, map_location=self.device, weights_only=False
                )
            except TypeError:
                checkpoint = torch.load(self.model_path, map_location=self.device)

            self._class_names = checkpoint.get("class_names", FALLBACK_CLASS_NAMES)
            self._img_size = int(checkpoint.get("img_size", IMG_SIZE))
            self._transform = build_transform(self._img_size, self.arch == "resnet18")
            model = build_network(self.arch, len(self._class_names)).to(self.device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            self._model = model

    def predict(self, image: Image.Image):
        """预测单张手势图片，返回 (类别名, 置信度 0~1)。"""
        self._ensure_model()
        tensor = self._transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self._model(tensor), dim=1)[0].cpu().numpy()
        index = int(probs.argmax())
        return self._class_names[index], float(probs[index])


# 每个模型一个单例，整个服务只加载一次
predictors = {key: GesturePredictor(key) for key in MODEL_REGISTRY}


def get_predictor(model_key=None):
    """按名称取预测器；不传则用默认模型（ResNet18），名称非法抛 ValueError。"""
    key = (model_key or DEFAULT_MODEL).strip().lower()
    if key not in predictors:
        raise ValueError(
            "不支持的模型：%s，可选值：%s" % (model_key, ", ".join(predictors))
        )
    return predictors[key]


def list_models():
    """返回可用模型列表，供 /models 接口与桌面端下拉框使用。"""
    return [
        {"key": item.key, "name": item.name, "available": item.available}
        for item in predictors.values()
    ]


# 兼容旧代码：默认模型单例
predictor = predictors[DEFAULT_MODEL]

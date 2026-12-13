# 手势图像分类系统

基于 PyTorch 的手势图像分类完整工程：数据采集 → 数据划分 → ResNet18 迁移学习训练 → 图形界面预测 → 知识蒸馏 → 集成预测。

- **分类类别（5 类）**：OK、比心、拳头、手掌、竖大拇指
- **输入**：任意 RGB 手势图片（统一缩放到 128×128）
- **输出**：类别名称 + 置信度（Softmax 概率）
- **默认登录账号**：`admin / 123456`、`user / 123456`

## 实测结果（本机 CPU，745 张爬虫数据）

| 模型 | 测试集准确率 | 说明 |
| --- | --- | --- |
| 教师模型（ResNet18 迁移学习，15 epoch，batch 32，lr 5e-4） | **75.33%**（113/150） | 最好 epoch 76.67% |
| 学生模型（蒸馏，T=2.0，α=2.0，20 epoch） | **74.67%** | 与教师基本持平 |
| 随机基线 | 20% | 5 类均分 |

> 训练集准确率 99.5%、测试集 75%，说明爬虫数据存在过拟合；补充真人拍摄样本、加强增强可继续提升。

## 目录结构

```
.
├── README.md
├── 手势图像分类系统·项目开发说明文档.md      # 详细开发文档
└── gesture_recognition/
    ├── 1.download_data.py            # ① 百度图片爬虫，按类别采集
    ├── 2.split_data.py               # ② 逐类 8:2 划分训练/测试集
    ├── 3.train_cnn.py                # ③ ResNet18 迁移学习训练与评估
    ├── 4.classifier_ui.py            # ④ 登录 + 本地图片预测界面
    ├── 5.classifier_camera_ui.py     # ⑤ 摄像头实时手势识别界面
    ├── 6.distillation_cnn.py         # ⑥ 知识蒸馏（教师 → 学生）
    ├── 7.distillation_predictor.py   # ⑦ 教师/学生/集成三模式预测界面
    ├── single_data_download.py       # 单类别爬虫（调试用）
    ├── user_info.txt                 # 登录账号
    ├── 拓展.txt                       # 后续扩展方向
    ├── gesture_images/               # 原始数据（已随仓库提供，5 类共 745 张）
    ├── gesture_images_split/         # 划分后数据（运行 ② 后生成，不入库）
    ├── models/                       # 模型输出目录（运行 ③⑥ 后生成，不入库）
    └── images/                       # 课堂演示用图片
```

## 环境准备

已在本机验证的环境：

```
Python      3.13.5
torch       2.11.0+cpu
torchvision 0.26.0+cpu
opencv      4.10.0
Pillow      12.2.0
matplotlib / requests / tqdm / numpy / tkinter
```

安装依赖：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python pillow numpy matplotlib requests tqdm
```

> 有 NVIDIA 显卡时，去 https://pytorch.org 选择对应 CUDA 版本的安装命令；代码用 `torch.device('cuda' if torch.cuda.is_available() else 'cpu')` 自动选择设备，无需改代码。

**运行约定**：所有脚本都在 `gesture_recognition/` 目录下执行（全部使用相对路径），Windows 下 `num_workers` 固定为 0。

## 运行步骤

### 步骤 1（可选）：采集手势图片

仓库已包含 `gesture_recognition/gesture_images/`（745 张）。要重新采集或扩充数据时执行：

```bash
cd gesture_recognition
python 1.download_data.py
```

每类 5 页 × 30 条 ≈ 150 张，保存到 `gesture_images/<类别名>/`。脚本会先访问百度图片首页获取 cookie（否则接口返回 `Forbid spider access`），并兼容接口的新旧两种 JSON 结构。

### 步骤 2：划分训练 / 测试集（8:2）

```bash
python 2.split_data.py
```

输出示例：

```
✋ 「OK」：总149张 → 训练集119张 | 测试集30张
...
📊 整体统计：训练集595张 | 测试集150张
```

生成 `gesture_images_split/train` 与 `gesture_images_split/test`，随机种子固定为 42，可重复划分。

### 步骤 3：训练教师模型

```bash
python 3.train_cnn.py
```

- 首次运行会自动下载 ResNet18 ImageNet 预训练权重（44.7 MB）
- 训练 15 个 epoch，Adam + 余弦学习率衰减（5e-4 → 1e-5）
- 产物：`models/gesture_classification_model.pth`、`training_history.png`、`prediction_<类别>.png`

预期输出结尾：

```
测试集最终准确率：0.7533 (113/150)
模型已保存为：./models\gesture_classification_model.pth
```

### 步骤 4：本地图片预测界面

```bash
python 4.classifier_ui.py
```

`admin / 123456` 登录 → 选择手势图片 → 「开始预测」，显示类别与置信度。

### 步骤 5：摄像头实时手势识别

```bash
python 5.classifier_camera_ui.py
```

- 打开摄像头后默认开启实时预测：每 0.3 秒对最新画面自动识别一次
- 可取消「实时预测」勾选框切回手动「拍照预测」
- 关闭窗口会自动 `cap.release()` 释放摄像头

> 识别效果依赖光照与构图：手部占画面 1/3 以上、避免逆光、背景尽量简单。

### 步骤 6：知识蒸馏（教师 → 学生）

```bash
python 6.distillation_cnn.py
```

- 前置条件：教师模型 `models/gesture_classification_model.pth` 已存在
- 教师参数冻结，学生从 ImageNet 权重初始化，蒸馏 20 epoch（T=2.0，α=2.0）
- 每个 epoch 保存测试准确率最高的学生模型：`models/distilled_gesture_model.pth`

### 步骤 7：集成预测界面

```bash
python 7.distillation_predictor.py
```

- 自动加载教师 + 学生模型并校验类别顺序一致
- 预测模式：单模型（教师 / 学生）或集成模型（两个模型 logits 取平均后 softmax）
- 支持本地图片与摄像头，摄像头打开后每 0.5 秒自动实时预测

## 完整命令速查

```bash
cd gesture_recognition

python 1.download_data.py        # 1. 采集图片（可选）
python 2.split_data.py           # 2. 8:2 划分数据集
python 3.train_cnn.py            # 3. 训练教师模型
python 4.classifier_ui.py        # 4. 本地图片预测界面
python 5.classifier_camera_ui.py # 5. 摄像头实时识别
python 6.distillation_cnn.py     # 6. 知识蒸馏
python 7.distillation_predictor.py # 7. 集成预测界面
```

## 模型文件说明

仓库**不包含**训练产物，需要按步骤生成：

| 文件 | 生成脚本 | 大小 |
| --- | --- | --- |
| `models/gesture_classification_model.pth` | `3.train_cnn.py` | 约 128 MB |
| `models/distilled_gesture_model.pth` | `6.distillation_cnn.py` | 约 128 MB |

> 单个文件超过 GitHub 100 MB 限制，因此已加入 `.gitignore`。

## 常见问题

| 现象 | 原因 | 解决 |
| --- | --- | --- |
| 界面提示「未找到模型文件」 | 模型还没训练 | 先运行 `3.train_cnn.py`；7 的学生模式还需 `6.distillation_cnn.py` |
| `size mismatch` | 权重与当前网络结构不匹配（本项目已从自定义 CNN 换成 ResNet18） | 删除旧 `models/*.pth` 后重新训练 |
| `未找到划分后的数据集目录！` | 没运行划分脚本 | 执行 `2.split_data.py` |
| 首次训练卡在下载权重 | 预训练权重 44.7 MB，网络慢 | 耐心等待；或手动下载 `resnet18-f37072fd.pth` 放入 `%USERPROFILE%\.cache\torch\hub\checkpoints\` |
| 摄像头打不开 / 第二次失败 | 摄像头被占用 | 正常关闭窗口释放；或改 `cv2.VideoCapture(1)` |
| 实时识别卡顿 | CPU 推理 + 每帧刷新 | 取消「实时预测」勾选框，改用拍照预测 |
| 爬虫下载 0 张 | 百度接口变更或反爬 | 接口参数以抓包为准；或直接使用仓库自带数据 |

## 核心技术要点

1. **训练与推理预处理必须一致**：Resize(128) + ToTensor + ImageNet Normalize
2. **类别名随模型保存**：checkpoint 内 `class_names`，推理时读取，不硬编码
3. **增强只用于训练集**：RandomRotation(12)、RandomHorizontalFlip、RandomResizedCrop(0.85~1.0)、ColorJitter
4. **GUI 只能在主线程更新**：子线程读帧入队列，主线程 `root.after()` 刷新；实时预测按固定间隔触发，避免拖慢画面
5. **资源显式释放**：`cap.release()`，否则摄像头二次打开失败
6. **集成策略**：教师与学生 logits 取平均后再 softmax，而不是概率平均
7. **五个脚本各自复制一份 `GestureCNN`**：文件名以数字开头不能互相 import，改网络结构必须同步修改 3/4/5/6/7

## 扩展方向

- **数字手势识别（0-9）**：类别扩到 10，可先用 MediaPipe 裁剪手部再分类
- **手势控制系统**：识别结果映射键盘快捷键（pyautogui），隔空控制播放/翻页
- **动态手势识别**：挥手、滑动等时序动作，改用 3D-CNN / RNN

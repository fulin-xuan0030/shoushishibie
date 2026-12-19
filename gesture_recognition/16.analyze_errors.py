# -*- coding: utf-8 -*-
"""错例分析：用改进模型跑测试集，输出混淆矩阵与错例拼图。"""

import os
import glob

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms

MODELS = './models'
CKPT = os.path.join(MODELS, 'gesture_classification_improved.pth')
TEST_DIR = './gesture_images_split_v4/test'
OUT_DIR = '../.screenshots'
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def load_model():
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    names = ck['class_names']
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(names))
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    size = int(ck.get('img_size', 224))
    tf = transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return model, names, tf


def font(size=16):
    for name in ['msyh.ttc', 'simhei.ttf', 'arial.ttf']:
        try:
            return ImageFont.truetype('C:/Windows/Fonts/' + name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def main():
    model, names, tf = load_model()
    wrong = []
    total = correct = 0
    per_class = {name: [0, 0] for name in names}
    for label, name in enumerate(names):
        files = []
        for ext in IMG_EXTS:
            files.extend(glob.glob(os.path.join(TEST_DIR, name, '*' + ext)))
            files.extend(glob.glob(os.path.join(TEST_DIR, name, '*' + ext.upper())))
        for path in sorted(set(files)):
            try:
                image = Image.open(path).convert('RGB')
            except Exception:
                continue
            tensor = tf(image).unsqueeze(0)
            with torch.inference_mode():
                probs = F.softmax(model(tensor), dim=1)[0]
            index = int(probs.argmax())
            total += 1
            per_class[name][1] += 1
            if index == label:
                correct += 1
                per_class[name][0] += 1
            else:
                wrong.append({
                    'path': path,
                    'true': name,
                    'pred': names[index],
                    'conf': float(probs[index]),
                })

    print('总准确率 %.4f (%d/%d)' % (correct / total, correct, total))
    for name in names:
        hit, cnt = per_class[name]
        print('  %s: %.3f (%d/%d)' % (name, hit / max(cnt, 1), hit, cnt))
    print('错例数量：%d' % len(wrong))

    os.makedirs(OUT_DIR, exist_ok=True)
    cell, cols = 150, 8
    for page in range(0, len(wrong), 40):
        chunk = wrong[page:page + 40]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new('RGB', (cell * cols, (cell + 22) * rows), (250, 250, 250))
        draw = ImageDraw.Draw(sheet)
        f = font(14)
        for i, item in enumerate(chunk):
            image = Image.open(item['path']).convert('RGB')
            image.thumbnail((cell - 6, cell - 6))
            x, y = (i % cols) * cell, (i // cols) * (cell + 22)
            sheet.paste(image, (x + 3, y + 3))
            draw.text((x + 4, y + cell - 18), '%s→%s %.2f' % (item['true'], item['pred'], item['conf']), fill=(180, 30, 30), font=f)
        out = os.path.join(OUT_DIR, 'misclassified_%d.jpg' % (page // 40 + 1))
        sheet.save(out, quality=88)
        print('错例拼图：%s' % out)


if __name__ == '__main__':
    main()

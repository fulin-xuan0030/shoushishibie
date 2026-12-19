# -*- coding: utf-8 -*-
"""错误复核：用指定权重评估指定测试集，并输出错例拼图。"""

import argparse
import glob
import os

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def font(size=14):
    for name in ['msyh.ttc', 'simhei.ttf', 'arial.ttf']:
        try:
            return ImageFont.truetype('C:/Windows/Fonts/' + name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--test-dir', required=True)
    parser.add_argument('--out', default='../.screenshots/clean/errors.jpg')
    args = parser.parse_args()

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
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

    wrong, total, correct = [], 0, 0
    for label, name in enumerate(names):
        files = []
        for ext in IMG_EXTS:
            files.extend(glob.glob(os.path.join(args.test_dir, name, '*' + ext)))
        for path in sorted(set(files)):
            try:
                image = Image.open(path).convert('RGB')
            except Exception:
                continue
            with torch.inference_mode():
                probs = F.softmax(model(tf(image).unsqueeze(0)), dim=1)[0]
            index = int(probs.argmax())
            total += 1
            if index == label:
                correct += 1
            else:
                wrong.append((path, name, names[index], float(probs[index])))

    print('准确率 %.4f (%d/%d)，错误 %d 张' % (correct / total, correct, total, len(wrong)))

    cell, cols = 150, 7
    rows = (len(wrong) + cols - 1) // cols
    sheet = Image.new('RGB', (cell * cols, (cell + 24) * rows), (248, 248, 248))
    draw = ImageDraw.Draw(sheet)
    f = font()
    for i, (path, true_name, pred_name, conf) in enumerate(wrong):
        image = Image.open(path).convert('RGB')
        image.thumbnail((cell - 6, cell - 6))
        x, y = (i % cols) * cell, (i // cols) * (cell + 24)
        sheet.paste(image, (x + 3, y + 3))
        draw.text((x + 4, y + cell - 20), os.path.basename(path)[:16], fill=(20, 20, 20), font=f)
        draw.text((x + 4, y + cell - 4), '%s->%s %.2f' % (true_name, pred_name, conf), fill=(170, 40, 40), font=f)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sheet.save(args.out, quality=88)
    print('错例拼图：%s' % args.out)


if __name__ == '__main__':
    main()

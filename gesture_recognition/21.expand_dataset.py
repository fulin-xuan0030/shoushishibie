# -*- coding: utf-8 -*-
"""扩充数据集：按多关键词抓取更多手势图，并做质量过滤与去重。

过滤规则：
    1. 能正常解码、宽高均 >= MIN_SIDE；
    2. 宽高比在 0.5~2.0 之间，排除超长条/海报；
    3. 与已有数据集及本次已下载图片做感知哈希去重。

输出：./gesture_images_raw2/<类别>/
"""

import glob
import os
import time

import requests
from PIL import Image

SAVE_ROOT = './gesture_images_raw2'
EXISTING_ROOTS = ['./gesture_images', './gesture_images_clean2']
MIN_SIDE = 200
MAX_PER_CLASS = 900
PAGE_SIZE = 30
MAX_PAGES = 14
PAGE_INTERVAL = 0.8
IMAGE_INTERVAL = 0.05
TIMEOUT = 8

KEYWORDS = {
    'OK': ['OK手势', 'ok手势 特写', 'ok hand sign', 'okay hand gesture'],
    '比心': ['比心手势', '手指比心', 'finger heart gesture', 'hand heart shape'],
    '拳头': ['握拳手势', '拳头 特写', 'clenched fist hand', 'fist hand gesture'],
    '手掌': ['张开手掌', '手掌 正面', 'open palm hand', 'palm hand gesture'],
    '竖大拇指': ['竖大拇指', '点赞手势', 'thumbs up hand', 'thumb up gesture'],
}

HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'),
    'Referer': 'https://image.baidu.com/',
    'Accept': 'text/plain, */*; q=0.01',
    'Accept-Language': 'zh-CN,zh;q=0.9',
}
ACJSON_URL = 'https://image.baidu.com/search/acjson'


def dhash(image, size=8):
    gray = image.convert('L').resize((size + 1, size), Image.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a, b):
    return bin(a ^ b).count('1')


def load_known_hashes():
    hashes = []
    for root in EXISTING_ROOTS:
        for path in glob.glob(os.path.join(root, '*', '*')):
            try:
                with Image.open(path) as image:
                    hashes.append(dhash(image.convert('RGB')))
            except Exception:
                continue
    print('已加载原有图片哈希 %d 条' % len(hashes))
    return hashes


def extract_items(payload):
    items = []
    data = payload.get('data') or []
    for entry in data:
        if not entry:
            continue
        url = (entry.get('hoverURL') or entry.get('middleURL')
               or entry.get('thumbURL') or entry.get('replaceUrl', [{}])[0].get('ObjURL'))
        if url:
            items.append(url)
    return items


def fetch_page(keyword, page):
    params = {
        'tn': 'resultjson_com', 'ipn': 'rj', 'word': keyword, 'queryWord': keyword,
        'pn': page * PAGE_SIZE, 'rn': PAGE_SIZE, 'ie': 'utf-8', 'oe': 'utf-8',
        'st': '-1', 'ic': '0', 'face': '0', 'istype': '2', 'nc': '1',
        'width': '1600', 'height': '1200',
    }
    try:
        response = requests.get(ACJSON_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
        response.raise_for_status()
        text = response.text
        if '\\' in text:
            text = text.encode().decode('unicode_escape', errors='ignore')
        import json
        return extract_items(json.loads(text, strict=False))
    except Exception:
        return []


def download(url, timeout=TIMEOUT):
    if url.startswith('//'):
        url = 'https:' + url
    if url.startswith('http://'):
        url = 'https://' + url[len('http://'):]
    try:
        response = requests.get(url, headers={'User-Agent': HEADERS['User-Agent']},
                                timeout=timeout, stream=True)
        response.raise_for_status()
        content = response.content
        if len(content) < 6000:
            return None
        import io
        image = Image.open(io.BytesIO(content)).convert('RGB')
        width, height = image.size
        if min(width, height) < MIN_SIDE:
            return None
        if not (0.5 <= width / height <= 2.0):
            return None
        return image
    except Exception:
        return None


def main():
    known = load_known_hashes()
    total_saved = 0
    for class_name, keywords in KEYWORDS.items():
        out_dir = os.path.join(SAVE_ROOT, class_name)
        os.makedirs(out_dir, exist_ok=True)
        saved = len(glob.glob(os.path.join(out_dir, '*')))
        for keyword in keywords:
            if saved >= MAX_PER_CLASS:
                break
            for page in range(MAX_PAGES):
                if saved >= MAX_PER_CLASS:
                    break
                for url in fetch_page(keyword, page):
                    if saved >= MAX_PER_CLASS:
                        break
                    image = download(url)
                    if image is None:
                        continue
                    digest = dhash(image)
                    if any(hamming(digest, h) <= 6 for h in known):
                        continue
                    known.append(digest)
                    saved += 1
                    total_saved += 1
                    image.save(os.path.join(out_dir, 'ext_%04d.jpg' % saved), quality=90)
                    time.sleep(IMAGE_INTERVAL)
                time.sleep(PAGE_INTERVAL)
            print('  %s ← %s：累计 %d 张' % (class_name, keyword, saved))
        print('%s 完成：%d 张' % (class_name, saved))
    print('本次共下载 %d 张到 %s' % (total_saved, SAVE_ROOT))


if __name__ == '__main__':
    main()

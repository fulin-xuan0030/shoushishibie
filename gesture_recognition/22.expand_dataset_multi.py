# -*- coding: utf-8 -*-
"""扩充数据集（多源版）：百度图片 + 360 图片，按多关键词抓取并做质量过滤与去重。

用法（在 gesture_recognition/ 下运行）：
    python 22.expand_dataset_multi.py

过滤规则：
    1. 能正常解码、宽高均 >= MIN_SIDE；
    2. 宽高比在 0.5~2.0 之间，排除超长条/海报；
    3. 与已有数据集及本次已下载图片做 dHash 去重（汉明距离 <= 6 视为重复）。

输出：./gesture_images_raw3/<类别>/
"""

import argparse
import glob
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image

SAVE_ROOT = './gesture_images_raw3'
EXISTING_ROOTS = [
    './gesture_images', './gesture_images_clean2',
    './gesture_images_raw2', './gesture_images_raw3',
    './gesture_images_hard',
]
MIN_SIDE = 200
MAX_PER_CLASS = 700
MIN_BYTES = 6000

UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')

KEYWORDS = {
    'OK': ['OK手势', 'ok手势', 'ok手势图片', 'okay hand sign', 'ok hand gesture'],
    '比心': ['比心手势', '手指比心', '比心 手势 图片', 'finger heart gesture', 'hand heart sign'],
    '拳头': ['握拳手势', '拳头 手势', '握拳 手部特写', 'clenched fist hand', 'fist hand gesture'],
    '手掌': ['张开手掌', '手掌 手势', '五指张开 手掌', 'open palm hand', 'palm hand gesture'],
    '竖大拇指': ['竖大拇指', '点赞手势', '大拇指 点赞 手势', 'thumbs up hand', 'thumb up gesture'],
}

# 针对 v3 剩余错例的难样本：不使用模型预筛，下载后逐张人工复核。
HARD_CASE_KEYWORDS = {
    '比心': [
        '双手比心手势', '双手比爱心', '双手心形手势', '双手拼爱心',
        '双手做成心形', 'two hands heart gesture', 'hands making heart shape',
        'hand heart shape both hands', 'heart shaped hands close up',
    ],
    '手掌': [
        '一只手摊开一只手点赞', '一手摊掌一手竖大拇指',
        '一手掌心向上 一手点赞', '摊开手掌 竖起大拇指 人物',
        'open palm other hand thumbs up', 'one hand open palm other thumbs up',
        'woman presenting with palm and thumbs up', 'man presenting with palm and thumbs up',
        'open palm and pointing finger', 'one hand palm up other hand pointing',
        'open palm and clenched fist', 'one hand open palm other fist',
    ],
}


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
    print('已加载已有图片哈希 %d 条' % len(hashes), flush=True)
    return hashes


def fix_url(url):
    if not url:
        return ''
    if url.startswith('//'):
        return 'https:' + url
    if url.startswith('http://'):
        return 'https://' + url[len('http://'):]
    return url


# ---------------- 数据源 1：360 图片 ----------------
def so360_urls(keyword, sn, session):
    params = {
        'q': keyword, 'src': 'srp', 'correct': keyword, 'sn': sn, 'pn': 60,
        'kn': 0, 'ln': 0, 'gn': 0, 'bkn': 0, 'dsp': 1, 'adv_tpl': 1,
        'lvl': 2, 't': 'media', 'cip': '', 'gsrc': '', 'lsrc': '',
        'list_type': 'image', 'fr': 'none', 'light': 0, 'n': 60,
    }
    try:
        response = session.get('https://image.so.com/j', params=params, timeout=12,
                               headers={'Referer': 'https://image.so.com/'})
        payload = json.loads(response.text)
    except Exception as e:
        print('  [360] 请求失败 sn=%d：%s' % (sn, repr(e)[:90]), flush=True)
        return []
    items = payload.get('list') or []
    urls = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = item.get('imgurl') or item.get('downurl') or item.get('thumb') or ''
        if url:
            urls.append(fix_url(url))
    return urls


# ---------------- 数据源 2：百度图片 ----------------
BAIDU_SESSION = None


def warm_up_baidu():
    global BAIDU_SESSION
    session = requests.Session()
    session.headers.update({
        'User-Agent': UA, 'Referer': 'https://image.baidu.com/',
        'Accept': 'text/plain, */*; q=0.01', 'Accept-Language': 'zh-CN,zh;q=0.9',
    })
    try:
        session.get('https://image.baidu.com/', timeout=12)
    except Exception as e:
        print('  [百度] 预热失败：%s' % repr(e)[:90], flush=True)
    BAIDU_SESSION = session


def baidu_urls(keyword, pn):
    if BAIDU_SESSION is None:
        warm_up_baidu()
    params = {
        'tn': 'resultjson_com', 'ipn': 'rj', 'ct': '201326592', 'is': '', 'fp': 'result',
        'fr': '', 'word': keyword, 'queryWord': keyword, 'cl': '2', 'lm': '-1',
        'ie': 'utf-8', 'oe': 'utf-8', 'st': '-1', 'z': '', 'ic': '0', 'hd': '',
        'latest': '', 'copyright': '', 's': '', 'se': '', 'tab': '', 'width': '',
        'height': '', 'face': '0', 'istype': '2', 'qc': '', 'nc': '1',
        'expermode': '', 'nojc': '0', 'isAsync': '', 'pn': pn, 'rn': 30, 'gsm': '1e',
    }
    try:
        response = BAIDU_SESSION.get('https://image.baidu.com/search/acjson', params=params, timeout=12)
        if len(response.text) < 300:
            return []
        payload = json.loads(response.text, strict=False)
    except Exception as e:
        print('  [百度] 请求失败 pn=%d：%s' % (pn, repr(e)[:90]), flush=True)
        return []
    items = [i for i in (payload.get('data') or []) if isinstance(i, dict)]
    urls = []
    for item in items:
        for key in ('hoverURL', 'middleURL', 'thumbURL', 'objURL', 'replaceUrl'):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                urls.append(fix_url(value.strip()))
                break
    return urls


def download(url, timeout=8):
    try:
        response = requests.get(url, timeout=timeout, headers={
            'User-Agent': UA,
            'Accept': 'image/avif,image/webp,image/apng,image/*,*/*;q=0.8',
        })
        content = response.content
        if len(content) < MIN_BYTES:
            return None
        image = Image.open(__import__('io').BytesIO(content)).convert('RGB')
        width, height = image.size
        if min(width, height) < MIN_SIDE:
            return None
        if not (0.5 <= width / height <= 2.0):
            return None
        return image
    except Exception:
        return None


def gather_urls(keywords, session):
    """把某类所有关键词、所有分页的图片链接收集起来并去重。"""
    urls = []
    for keyword in keywords:
        for sn in (0, 60, 120, 180):
            urls.extend(so360_urls(keyword, sn, session))
            time.sleep(0.4)
        for pn in (0, 30, 60, 90):
            urls.extend(baidu_urls(keyword, pn))
            time.sleep(random.uniform(0.8, 1.2))
        print('  [链接] %s → 累计 %d 条（去重后 %d）' % (keyword, len(urls), len(set(urls))), flush=True)
    return list(dict.fromkeys(urls))


def main():
    global SAVE_ROOT, MAX_PER_CLASS, KEYWORDS
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=['default', 'hard'], default='default')
    parser.add_argument('--save-root', default=None)
    parser.add_argument('--max-per-class', type=int, default=None)
    parser.add_argument('--only-class', default=None, help='只采集指定类别')
    args = parser.parse_args()
    if args.preset == 'hard':
        KEYWORDS = HARD_CASE_KEYWORDS
        SAVE_ROOT = args.save_root or './gesture_images_hard'
        MAX_PER_CLASS = args.max_per_class or 450
    else:
        SAVE_ROOT = args.save_root or SAVE_ROOT
        MAX_PER_CLASS = args.max_per_class or MAX_PER_CLASS
    if args.only_class:
        if args.only_class not in KEYWORDS:
            raise ValueError('未知类别：%s' % args.only_class)
        KEYWORDS = {args.only_class: KEYWORDS[args.only_class]}

    os.makedirs(SAVE_ROOT, exist_ok=True)
    known = load_known_hashes()
    session = requests.Session()
    session.headers.update({'User-Agent': UA})

    total_saved = 0
    for class_name, keywords in KEYWORDS.items():
        out_dir = os.path.join(SAVE_ROOT, class_name)
        os.makedirs(out_dir, exist_ok=True)
        saved = len(glob.glob(os.path.join(out_dir, '*')))
        print('==== %s 开始，已有 %d 张 ====' % (class_name, saved), flush=True)

        urls = gather_urls(keywords, session)
        print('  %s 候选链接 %d 条，开始并发下载' % (class_name, len(urls)), flush=True)

        saved_lock = threading.Lock()

        def handle(image, digest):
            with saved_lock:
                if any(hamming(digest, h) <= 6 for h in known):
                    return False
                known.append(digest)
                return True

        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = {pool.submit(download, url): url for url in urls}
            for future in as_completed(futures):
                if saved >= MAX_PER_CLASS:
                    for pending in futures:
                        pending.cancel()
                    break
                image = future.result()
                if image is None:
                    continue
                digest = dhash(image)
                if not handle(image, digest):
                    continue
                with saved_lock:
                    saved += 1
                    current = saved
                    total_saved += 1
                image.save(os.path.join(out_dir, 'ext_%04d.jpg' % current), quality=90)
        print('%s 完成：%d 张' % (class_name, saved), flush=True)

    print('本次共新增 %d 张到 %s' % (total_saved, SAVE_ROOT), flush=True)


if __name__ == '__main__':
    main()

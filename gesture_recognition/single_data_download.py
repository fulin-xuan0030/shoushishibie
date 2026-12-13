# -*- coding: utf-8 -*-
"""
单类别手势图片爬虫（仅「拳头」，供单独调试 / 快速试爬使用）

用法（必须在 gesture_recognition/ 目录下运行）：
    python single_data_download.py

与 1.download_data.py 的区别：
    只爬一个类别、页数更多（10 页），且不自动划分数据集。
"""

import os
import time
import random
import requests
from PIL import Image
from io import BytesIO

KEYWORD = '拳头手势'
CLASS_NAME = '拳头'
SAVE_ROOT = './gesture_images'
MAX_PAGES = 10
PAGE_SIZE = 30
PAGE_INTERVAL = 1.5
IMAGE_INTERVAL = 0.3
TIMEOUT = 10

HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'),
    'Referer': 'https://image.baidu.com/',
    'Accept': 'text/plain, */*; q=0.01',
}
ACJSON_URL = 'https://image.baidu.com/search/acjson'


def fix_image_url(url):
    if not url:
        return ''
    if url.startswith('//'):
        return 'https:' + url
    if url.startswith('http://'):
        return 'https://' + url[len('http://'):]
    return url


def extract_items(payload):
    """兼容新旧两种接口结构：data 为列表，或 data.images 为列表。"""
    if not isinstance(payload, dict):
        return []
    data = payload.get('data')
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ('images', 'listData', 'dataList', 'result'):
            items = data.get(key)
            if isinstance(items, list):
                return [item for item in items if isinstance(item, dict)]
    return []


def pick_image_url(item):
    for key in ('thumburl', 'thumbURL', 'middleurl', 'middleURL',
                'hoverurl', 'hoverURL', 'objurl', 'objURL', 'replaceUrl'):
        url = item.get(key)
        if isinstance(url, str) and url.strip():
            return url.strip()
    return ''


def get_image_urls(keyword, max_pages=MAX_PAGES):
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get('https://image.baidu.com/', timeout=TIMEOUT)   # 取 cookie，避免 Forbid spider access
    except Exception as e:
        print('  访问首页获取 cookie 失败：%s' % e)
    urls = []
    for page in range(max_pages):
        params = {
            'tn': 'resultjson_com', 'logid': '1234567890', 'ipn': 'rj',
            'ct': '201326592', 'is': '', 'fp': 'result', 'fr': '',
            'word': keyword, 'queryWord': keyword, 'cl': '2', 'lm': '-1',
            'ie': 'utf-8', 'oe': 'utf-8', 'st': '-1', 'z': '', 'ic': '',
            'hd': '', 'latest': '', 'copyright': '', 's': '', 'se': '',
            'tab': '', 'width': '', 'height': '', 'face': '0', 'istype': '2',
            'qc': '', 'nc': '1', 'expermode': '', 'nojc': '0', 'isAsync': '',
            'pn': page * PAGE_SIZE, 'rn': PAGE_SIZE, 'gsm': '1e', 'newReq': '1',
        }
        try:
            resp = session.get(ACJSON_URL, params=params, timeout=TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            items = extract_items(payload)
        except Exception as e:
            print('  第 %d 页请求失败：%s' % (page + 1, e))
            time.sleep(PAGE_INTERVAL)
            continue
        for item in items:
            url = pick_image_url(item)
            if url:
                urls.append(fix_image_url(url))
        print('  第 %d 页解析到 %d 条链接' % (page + 1, len(items)))
        time.sleep(PAGE_INTERVAL)
    return list(dict.fromkeys(urls))


def download_image(url, save_path):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
        if resp.status_code != 200:
            return False
        content_type = resp.headers.get('Content-Type', '')
        if content_type and not content_type.lower().startswith('image'):
            return False
        content = b''
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                content += chunk
        if len(content) < 1024:
            return False
        with Image.open(BytesIO(content)) as img:
            img.verify()
        with open(save_path, 'wb') as f:
            f.write(content)
        return True
    except Exception:
        return False


def run():
    save_dir = os.path.join(SAVE_ROOT, CLASS_NAME)
    os.makedirs(save_dir, exist_ok=True)
    print('开始爬取「%s」图片...' % CLASS_NAME)

    urls = get_image_urls(KEYWORD)
    success = 0
    for idx, url in enumerate(urls, start=1):
        save_path = os.path.join(save_dir, '%d.jpg' % idx)
        if os.path.exists(save_path):
            continue
        if download_image(url, save_path):
            success += 1
        elif os.path.exists(save_path):
            try:
                os.remove(save_path)
            except OSError:
                pass
        time.sleep(IMAGE_INTERVAL + random.uniform(0, 0.1))

    print('「%s」爬取完成，共下载 %d 张图片' % (CLASS_NAME, success))
    print('图片保存在 %s 目录下' % save_dir)

    # 单类调试脚本不自动划分数据集；需要划分时单独运行：
    #     python 2.split_data.py


if __name__ == '__main__':
    run()

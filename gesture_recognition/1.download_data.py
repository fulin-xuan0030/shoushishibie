# -*- coding: utf-8 -*-
"""
① 手势图片采集（百度图片爬虫）

用法（必须在 gesture_recognition/ 目录下运行）：
    python 1.download_data.py

说明：
    1. 调用百度图片异步 JSON 接口，按关键词分页取图；
    2. 每类默认抓 5 页 × 30 条，保存到 ./gesture_images/<类别名>/；
    3. 每页间隔 1.5s、每张图间隔 0.3s，降低被反爬的概率。
"""

import os
import time
import random
import requests

# 关键词 → 类别文件夹名（与训练时的类别名保持一致）
KEYWORD_CLASSES = [
    ('拳头手势', '拳头'),
    ('手掌手势', '手掌'),
    ('OK手势', 'OK'),
    ('比心手势', '比心'),
    ('竖大拇指手势', '竖大拇指'),
]

SAVE_ROOT = './gesture_images'
MAX_PAGES = 5          # 每类抓取页数
PAGE_SIZE = 30         # 每页条数
PAGE_INTERVAL = 1.5    # 每页间隔（秒）
IMAGE_INTERVAL = 0.3   # 每张图间隔（秒）
TIMEOUT = 10

HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'),
    'Referer': 'https://image.baidu.com/',
    'Accept': 'text/plain, */*; q=0.01',
    'Accept-Language': 'zh-CN,zh;q=0.9',
}

# 百度图片异步接口
ACJSON_URL = 'https://image.baidu.com/search/acjson'


def fix_image_url(url):
    """补全协议头，兼容 //img0.baidu.com/... 这种省略协议的地址。"""
    if not url:
        return ''
    if url.startswith('//'):
        return 'https:' + url
    if url.startswith('http://'):
        return 'https://' + url[len('http://'):]
    return url


def extract_items(payload):
    """从接口返回中取出图片条目列表，兼容新旧两种 JSON 结构。

    旧结构：{"data": [ {...}, {...} ]}
    新结构：{"data": {"images": [ {...}, {...} ], "hasMore": 1}}
    """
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
    """按优先级取图片地址：优先缩略图（体积小，适合 128×128 输入），其次原图。"""
    for key in ('thumburl', 'thumbURL', 'middleurl', 'middleURL',
                'hoverurl', 'hoverURL', 'objurl', 'objURL', 'replaceUrl'):
        url = item.get(key)
        if isinstance(url, str) and url.strip():
            return url.strip()
    return ''


class BaiduImageSpider:
    """百度图片爬虫：翻页取链接 + 下载图片。"""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._warmed_up = False

    def warm_up(self):
        """先访问一次首页拿到 cookie，否则接口会返回 Forbid spider access。"""
        if self._warmed_up:
            return
        try:
            self.session.get('https://image.baidu.com/', timeout=TIMEOUT)
        except Exception as e:
            print('  访问首页获取 cookie 失败：%s' % e)
        self._warmed_up = True

    def get_image_urls(self, keyword, max_pages=MAX_PAGES):
        """按关键词翻页采集图片链接。"""
        self.warm_up()
        all_urls = []
        for page in range(max_pages):
            pn = page * PAGE_SIZE
            params = {
                'tn': 'resultjson_com',
                'logid': '1234567890',
                'ipn': 'rj',
                'ct': '201326592',
                'is': '',
                'fp': 'result',
                'fr': '',
                'word': keyword,
                'queryWord': keyword,
                'cl': '2',
                'lm': '-1',
                'ie': 'utf-8',
                'oe': 'utf-8',
                'adpicid': '',
                'st': '-1',
                'z': '',
                'ic': '',
                'hd': '',
                'latest': '',
                'copyright': '',
                's': '',
                'se': '',
                'tab': '',
                'width': '',
                'height': '',
                'face': '0',
                'istype': '2',
                'qc': '',
                'nc': '1',
                'expermode': '',
                'nojc': '0',
                'isAsync': '',
                'pn': pn,
                'rn': PAGE_SIZE,
                'gsm': '1e',
                'newReq': '1',
            }
            try:
                resp = self.session.get(ACJSON_URL, params=params, timeout=TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                print('  第 %d 页请求失败：%s' % (page + 1, e))
                time.sleep(PAGE_INTERVAL)
                continue

            items = extract_items(data)
            page_count = 0
            if not items:
                message = data.get('message') if isinstance(data, dict) else ''
                if message:
                    print('  第 %d 页无数据（接口返回：%s），可能触发反爬或接口已变更'
                          % (page + 1, message))
                time.sleep(PAGE_INTERVAL)
                continue
            for item in items:
                url = pick_image_url(item)
                if not url:
                    continue
                all_urls.append(fix_image_url(url))
                page_count += 1

            print('  第 %d 页解析到 %d 条链接' % (page + 1, page_count))
            time.sleep(PAGE_INTERVAL)
        return all_urls

    def download_image(self, url, save_path):
        """下载单张图片，校验 Content-Type 与文件完整性，成功返回 True。"""
        try:
            resp = self.session.get(url, timeout=TIMEOUT, stream=True)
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
            # 用 PIL 验证图片头，过滤损坏 / 非图片内容
            from PIL import Image
            from io import BytesIO
            with Image.open(BytesIO(content)) as img:
                img.verify()
            with open(save_path, 'wb') as f:
                f.write(content)
            return True
        except Exception:
            return False


def run():
    """逐类别采集手势图片。"""
    os.makedirs(SAVE_ROOT, exist_ok=True)
    spider = BaiduImageSpider()

    for keyword, class_name in KEYWORD_CLASSES:
        save_dir = os.path.join(SAVE_ROOT, class_name)
        os.makedirs(save_dir, exist_ok=True)
        print('开始爬取「%s」图片...' % class_name)

        urls = spider.get_image_urls(keyword, max_pages=MAX_PAGES)
        urls = list(dict.fromkeys(urls))  # 去重，保持顺序

        success = 0
        for idx, url in enumerate(urls, start=1):
            save_path = os.path.join(save_dir, '%d.jpg' % idx)
            if os.path.exists(save_path):
                continue
            if spider.download_image(url, save_path):
                success += 1
            else:
                if os.path.exists(save_path):
                    try:
                        os.remove(save_path)
                    except OSError:
                        pass
            time.sleep(IMAGE_INTERVAL + random.uniform(0, 0.1))

        print('「%s」爬取完成，共下载 %d 张图片' % (class_name, success))

    print('所有手势图片爬取完成！图片保存在 %s 目录下' % SAVE_ROOT)


if __name__ == '__main__':
    run()

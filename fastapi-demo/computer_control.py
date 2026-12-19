"""执行网页手势映射的本机键盘白名单动作。"""

import pyautogui


ACTION_KEYS = {
    "play_pause": "space",
    "enter": "enter",
    "escape": "esc",
    "next": "right",
    "previous": "left",
    "volume_up": "volumeup",
    "volume_down": "volumedown",
    "mute": "volumemute",
}

ACTION_LABELS = {
    "play_pause": "播放 / 暂停",
    "enter": "确认",
    "escape": "退出 / 取消",
    "next": "下一项",
    "previous": "上一项",
    "volume_up": "增加音量",
    "volume_down": "降低音量",
    "mute": "静音 / 取消静音",
}

pyautogui.FAILSAFE = True


def execute_action(action: str) -> str:
    """只执行预定义动作，绝不接受网页传入的任意按键。"""
    if action not in ACTION_KEYS:
        raise ValueError("不支持的电脑控制动作")
    pyautogui.press(ACTION_KEYS[action])
    return ACTION_LABELS[action]

# -*- coding: utf-8 -*-
"""配置加载：内置默认值 + config.yaml 深合并，并把相对路径解析为绝对路径。"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict

import yaml

DEFAULTS: Dict[str, Any] = {
    "backend": "auto",          # auto | win32 | adb
    "dry_run": False,
    "window": {
        "title_keywords": ["知到", "应用宝"],
        "min_width": 480,
        "min_height": 360,
        "force_foreground": True,
        "auto_elevate": True,          # 目标进程是管理员时自动带 UAC 重启，否则点击会被系统丢弃
    },
    "adb": {
        "adb_path": "adb",
        "ports": [5555, 5556, 7555, 16384, 21503, 62001, 62025, 62026],
    },
    "detect": {
        "templates_dir": "templates",
        "scales": [0.9, 1.0, 1.1],
        "thresholds": {
            "popup": 0.82,
            "play": 0.85,
            "finished": 0.85,
            "confirm": 0.85,
            "pause": 0.85,
        },
        "diff_ratio": 0.012,
        "safety_ocr_every_n": 6,
    },
    # 竖屏手机版布局（应用宝 PC 版知到）。比例相对于窗口客户区。
    "layout": {
        "video_region": [0.0, 0.07, 0.90, 0.40],   # 视频画面所在区域，用于判断是否在播放
        "toolbar_region": [0.90, 0.0, 1.0, 1.0],   # 右侧悬浮工具条，自动点击一律避开
        "title_region": [0.0, 0.0, 1.0, 0.06],     # 顶部标题栏，同样避开
        "resume_point": [0.40, 0.22],              # 唤醒播放时点画面哪个位置
        # 底部固定栏：问答 / 资料 / 缓存 三个按钮 + 免责声明。
        # 它们不是题目内容，OCR 却会把下载图标读成字母 G、把免责声明读成选项，
        # 结果「点选项」变成「点问答」（实测事故）。识别阶段直接整条丢弃。
        # 真弹窗的选项在 0.42~0.55，按钮最深到 0.83，0.86 不会误伤。
        "bottom_bar_region": [0.0, 0.86, 1.0, 1.0],
    },
    "ocr": {
        "min_conf": 0.5,
        "mask_regions": [],                        # 识别前涂白的区域；空=用 layout 的安全区
    },
    "answer": {
        # 只有一种策略：试错看反馈。不存题库、不猜答案、不调大模型。
        "fallback": "pause_and_alert",   # 所有选项都试过还关不掉 → 暂停 90 秒提醒人工
        "feedback": {
            "settle": 0.5,               # 点完选项先停一下，等界面渲染
            "watch": 4.0,                # 点完最多轮询多久（文案会一闪而过）
            "poll": 0.45,                # 轮询间隔
            "row_pad": 16,               # 选项文字上下扩展像素，用于把色块归属到行
            "hit_threshold": 0.32,       # 覆盖率超过多少算命中
            "min_cover": 0.5,            # 色块与行带的重叠至少要占色块高度的比例
            "min_area_ratio": 0.0010,    # 色块最小面积（相对整帧），滤掉噪点
        "sat_min": 60,
        "val_min": 70,
        "sat_min_pale": 12,          # 淡色档：浅底纹饱和度可能只有 10~40
        "val_min_pale": 150,
        "pale_hit_threshold": 0.6,   # 淡色底纹必须几乎铺满整行才算命中
            "green_hue": [[35, 95]],
            "red_hue": [[0, 22], [168, 180]],   # 含橙红：知到选中态约 H≈14
            "debug": True,               # 把判定依据画成图存 logs/shots/
        },
    },
    "action": {
        "click_jitter_px": 3,
        "delay_before_click": [0.25, 0.70],
        "delay_after_option": [0.45, 1.10],
        "after_click_wait": 1.6,
        "auto_next": True,
        "max_option_rounds": 6,
        "multi_rounds": 12,
    },
    # 点击投递策略：应用宝 PC 版是容器窗口，被浮窗挡住或容器丢弃合成输入时，
    # 全局点击会「返回成功但不生效」。所以按顺序尝试并用像素变化校验结果。
    "click": {
        "order": ["global", "message", "focus_global"],
        "verify_wait": 0.45,        # 点完等多久看界面变化
        "verify_pad_x": 0,          # 0 = 整行通带（徽标在左、文字在右，只截点击点附近会漏判）
        "verify_pad_y": 42,
        "verify_pixel_delta": 18,   # 单像素差异超过多少算“变了”
        "verify_changed_px": 30,    # 变化像素超过多少算点击生效
        "keep_front_seconds": 8,    # 每隔多久检查一次窗口是否被遮挡（命中测试很便宜，密一点更稳）
    },
    "runtime": {
        "max_hours": 6,
        "fps": 1.5,
        "stall_seconds": 25,
        "ended_seconds": 90,
        # 静止时盲点画面唤醒的最小间隔。视频在播但画面本身静止（PPT 讲解）时，
        # 点一下会把播放点成暂停，所以两次盲点之间必须隔很久。
        "wake_cooldown_seconds": 8,
        "abort_on_mouse_corner": True,
        "log_dir": "logs",
        "screenshot_on_error": True,
        "screenshot_keep_days": 3,
        "beep": True,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并，override 优先；list 整体替换。"""
    out = copy.deepcopy(base)
    if not isinstance(override, dict):
        return out
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _abs(base: str, path: str) -> str:
    if not path:
        return base
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """加载配置。path 为空时用脚本同目录的 config.yaml，并保留 DEFAULTS 兜底。"""
    cfg = copy.deepcopy(DEFAULTS)
    if not path:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    path = os.path.abspath(path)

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        cfg = _deep_merge(cfg, user)

    base = os.path.dirname(path)
    cfg["_base"] = base
    cfg["_paths"] = {
        "root": base,
        "config": path,
        "templates": _abs(base, cfg["detect"]["templates_dir"]),
        "logs": _abs(base, cfg["runtime"]["log_dir"]),
    }
    for key in ("templates", "logs"):
        os.makedirs(cfg["_paths"][key], exist_ok=True)
    return cfg

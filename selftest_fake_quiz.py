# -*- coding: utf-8 -*-
"""真图回归：正常播放页不得被当成弹题，真弹窗必须照旧能解析。

这几张图都是真机截图，放在 tests/fixtures 里：

    page_normal_1/2/3.png   正常播放页（视频 + 章节列表 + 底部「问答/资料/缓存」栏）
    quiz_judge_real.png     真弹窗（判断题，答错状态，「正确答案：A」）

事故背景：page_normal_1 这种页面，OCR 会把底部「缓存」旁的下载图标读成字母 G，
把免责声明那行当选项 H，于是「点选项」正好点在「问答」按钮上，弹出问答面板。
本用例就是钉死这条回归。

用法：
    python selftest_fake_quiz.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ocr_q  # noqa: E402
from config import load_config  # noqa: E402
from logkit import setup_logging  # noqa: E402

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")

CASES = [
    ("正常播放页 1（正文 + 底栏）", "page_normal_1.png", None),
    ("正常播放页 2（有播放按钮）", "page_normal_2.png", None),
    ("正常播放页 3", "page_normal_3.png", None),
    ("真弹窗（判断题 / 回答错误）", "quiz_judge_real.png", "judge"),
]


def main() -> int:
    cfg = load_config("config.yaml")
    log = setup_logging(cfg)
    eng = ocr_q.OcrEngine(cfg, log)

    fails = 0
    skips = 0
    for name, fname, expect in CASES:
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            print(f"[SKIP] {name}：缺文件 {path}")
            skips += 1
            continue
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"[SKIP] {name}：图片读不出来")
            skips += 1
            continue

        h = frame.shape[0]
        lines, quiz = eng.read_quiz(frame)
        state = ocr_q.dialog_state(lines)
        head = f"{name:<26} lines={len(lines):2d} state={state:<7}"
        if quiz is None:
            print(f"{head} quiz=None")
        else:
            ys = ",".join(f"{o.letter}:{(o.y + o.h / 2) / h:.2f}" for o in quiz.options)
            print(f"{head} quiz={quiz.qtype} opts=[{ys}] stem={quiz.stem[:24]!r}")

        if expect is None:
            if quiz is not None or state == "quiz":
                fails += 1
                print(f"    ❌ 正常页被误判成题，回归失败")
            else:
                print("    ✅ 正确忽略")
        else:
            if quiz is None or quiz.qtype != expect:
                fails += 1
                print(f"    ❌ 真弹窗漏识别（期望 {expect}）")
            else:
                print("    ✅ 正确识别")

    print("-" * 62)
    if fails:
        print(f"回归失败 {fails} 项")
        return 1
    if skips:
        print(f"全部通过 ✅（跳过 {skips} 项）")
    else:
        print("全部通过 ✅  正常页不误判 / 真弹窗不错漏")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""单张截图的诊断工具：把「脚本看到什么」全部打印出来。

用途：界面改版、识别不对、反馈老 unknown 时，截一张图丢进来，一眼看出
是 OCR 没读出来、还是解析错位、还是颜色阈值不对。

    python inspect_frame.py D:\\shots\\quiz.png
    python inspect_frame.py quiz.png --save       # 顺便存一张判定依据图

支持中文路径（cv2.imread 在 Windows 上读不了中文路径，这里用 imdecode 绕开）。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402

import feedback as fbmod  # noqa: E402
from config import load_config  # noqa: E402
from logkit import setup_logging  # noqa: E402
from ocr_q import OcrEngine, dialog_state, parse_quiz  # noqa: E402


def imread_unicode(path: str):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="截图路径")
    ap.add_argument("-c", "--config", default=None, help="配置文件路径")
    ap.add_argument("--save", action="store_true", help="存一张反馈判定依据图")
    args = ap.parse_args()

    if not os.path.exists(args.image):
        print(f"文件不存在：{args.image}")
        return 2

    img = imread_unicode(args.image)
    if img is None:
        print("图片读不出来，换一张 PNG/JPG 试试")
        return 2

    cfg = load_config(args.config)
    log = setup_logging(cfg)
    h, w = img.shape[:2]
    print(f"图像：{w} x {h}")
    print(f"工具栏安全区：x >= {float(cfg['layout']['toolbar_region'][0]) * w:.0f} px 起禁止点击")
    print("=" * 66)

    ocr = OcrEngine(cfg, log)
    lines = ocr.read(img)

    print(f"[1] OCR 行数：{len(lines)}")
    for line in lines:
        print(f"   ({line.x:>5},{line.y:>5},{line.w:>4},{line.h:>3}) conf={line.conf:.2f}  {line.text}")

    print(f"\n[2] 对话框状态：{dialog_state(lines)}")

    print("\n[3] 解析结果")
    quiz = parse_quiz(lines)
    if quiz is None:
        print("   解析不出题目 —— 要么不是弹题，要么排版还没适配")
    else:
        print(f"   题型：{quiz.qtype}")
        print(f"   题干：{quiz.stem}")
        for opt in quiz.options:
            print(f"   {opt.letter}. {opt.text:<22} 行框=({opt.x},{opt.y},{opt.w},{opt.h}) 点击点={opt.center}")

        print("\n[4] 反馈判定（颜色）")
        fcfg = cfg["answer"]["feedback"]
        states, gb, rb = fbmod.analyze_options(img, quiz.options, fcfg)
        for i, st in enumerate(states):
            print(f"   {quiz.options[i].letter}: {st}")
        print(f"   → {fbmod.judge(states, fcfg)}")
        print(f"   绿块 {len(gb)} 个 / 红块 {len(rb)} 个")

        print("\n[5] 反馈判定（文案）")
        text = "".join(line.text for line in lines)
        status, letter = fbmod.parse_text_signals(text)
        print(f"   状态={status or '-'}  正确答案字母={letter or '-'}")

        if args.save:
            canvas = fbmod.debug_image(img, quiz.options, states, gb, rb)
            out = os.path.splitext(args.image)[0] + "_judged.png"
            ok, buf = cv2.imencode(".png", canvas)
            if ok:
                buf.tofile(out)
                print(f"\n判定依据图：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

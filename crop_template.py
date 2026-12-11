# -*- coding: utf-8 -*-
"""模板抓取工具。

用法：
    python crop_template.py popup       # 抓弹题窗口的一个特征区域
    python crop_template.py play        # 抓播放按钮
    python crop_template.py finished    # 抓本节结束标记
    python crop_template.py confirm     # 抓确认按钮

流程：截图 → 弹窗显示 → 鼠标框选 → 回车确认（c 取消）→ 保存为 templates/<name>.png。
技巧：先让界面停在你想要的那个状态（比如让弹题出来），再执行命令。
      --delay 5 可留 5 秒准备时间。
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from capture import build_backend, enable_dpi_awareness  # noqa: E402
from config import load_config  # noqa: E402
from logkit import setup_logging  # noqa: E402


def draw_grid(frame, step: float = 0.1):
    """画 10% 格线并标注比例，用来读 config.yaml 里 layout.* 的四个数。"""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    for i in range(1, int(round(1 / step))):
        x = int(w * i * step)
        y = int(h * i * step)
        cv2.line(canvas, (x, 0), (x, h), (0, 200, 255), 1)
        cv2.line(canvas, (0, y), (w, y), (0, 200, 255), 1)
        cv2.putText(canvas, f"{i * step:.1f}", (x + 2, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{i * step:.1f}", (2, y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", help="模板名，如 popup / play / finished / confirm")
    parser.add_argument("-c", "--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    parser.add_argument("--delay", type=float, default=3.0, help="截图前的等待秒数")
    parser.add_argument("--full", action="store_true", help="只保存整窗截图到 debug/，不裁剪")
    parser.add_argument("--grid", action="store_true", help="在截图上画 10%% 比例格线，方便读 layout 参数")
    args = parser.parse_args()

    cfg = load_config(args.config)
    enable_dpi_awareness()
    log = setup_logging(cfg)

    backend = build_backend(cfg, log)
    if not backend.attach():
        log.error("找不到目标窗口，先把知到/应用宝打开")
        return 1

    if args.delay > 0:
        log.info("%.0f 秒后截图，请把界面切到目标状态…", args.delay)
        import time
        for left in range(int(args.delay), 0, -1):
            log.info("倒计时 %d", left)
            time.sleep(1)

    frame = backend.grab()
    if frame is None:
        log.error("截图失败")
        return 1

    debug_dir = os.path.join(cfg["_paths"]["logs"], "shots")
    os.makedirs(debug_dir, exist_ok=True)

    if args.grid:
        frame = draw_grid(frame)
        path = os.path.join(debug_dir, "grid_full.png")
        cv2.imwrite(path, frame)
        log.info("带格线整窗截图已保存：%s（每格 10%%）", path)

    if args.full or not args.name:
        path = os.path.join(debug_dir, f"full_{np.random.randint(1000, 9999)}.png")
        cv2.imwrite(path, frame)
        log.info("整窗截图已保存：%s", path)
        return 0

    log.info("请在弹出窗口里框选模板区域，回车确认，c 取消")
    roi = cv2.selectROI("select template region", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    x, y, w, h = [int(v) for v in roi]
    if w < 6 or h < 6:
        log.warning("选区太小（%dx%d），已取消", w, h)
        return 1

    crop = frame[y:y + h, x:x + w]
    out = os.path.join(cfg["_paths"]["templates"], f"{args.name}.png")
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        log.error("编码失败")
        return 1
    buf.tofile(out)
    log.info("模板已保存：%s（%dx%d）", out, w, h)
    return 0


if __name__ == "__main__":
    sys.exit(main())

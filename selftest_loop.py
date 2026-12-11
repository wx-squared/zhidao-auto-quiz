# -*- coding: utf-8 -*-
"""闭环模拟自检：假窗口 + 真 OCR，把整个「点错 → 看反馈 → 改点 → 弹窗关闭」跑一遍。

这是唯一不依赖真机就能验证**点击逻辑**的手段。四个场景：
    [1] 单选 · 颜色高亮纠正
    [2] 单选 · 只有文案「答题错误 正确答案：C」
    [3] 单选 · 完全没有反馈（考验穷举 + 不卡死）
    [4] 多选 · 提交后标绿，靠记账重勾

    python selftest_loop.py

注意：会把 Watcher._press_enter 打桩成空操作，绝不真的敲你的键盘。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import logging

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402

import main as mainmod  # noqa: E402
from config import load_config  # noqa: E402
from logkit import setup_logging  # noqa: E402
from selftest_ocr import draw_text, pick_font  # noqa: E402

W, H = 900, 1600
CARD = (60, 300, 840, 1180)
BADGE_X = 156
BODY_X = 226
STEM_Y = 430
OPT_Y0 = 560
OPT_GAP = 118

OPTIONS = ["祆教", "佛教", "摩尼教", "景教"]
LETTERS = "ABCD"


class Screen:
    """假弹窗：维护自己的状态，按状态渲染成图。"""

    def __init__(self, qtype="single", correct=(0,), mode="color", options=None, stem=None,
                 inert=False):
        self.qtype = qtype
        self.correct = set(correct)
        self.mode = mode            # color | text | silent
        self.inert = inert          # True = 点什么都没反应（模拟完全无反馈的界面）
        self.options = options or OPTIONS
        self.stem = stem or "粟特人在华传播的宗教不包括："
        self.letters = LETTERS[: len(self.options)]
        self.open = True
        self.selected: set = set()
        self.wrong_pick: set = set()
        self.revealed = False
        self.clicks: list = []

    # ---------------- 渲染 ---------------- #
    def render(self) -> np.ndarray:
        font = pick_font()
        img = np.full((H, W, 3), 40, dtype=np.uint8)
        if not self.open:
            # 弹窗已关：深灰画面 + 无文字（不会解析成题目）
            cv2.rectangle(img, (0, 0), (W, 420), (60, 52, 44), -1)
            return img

        cv2.rectangle(img, (CARD[0], CARD[1]), (CARD[2], CARD[3]), (255, 255, 255), -1)
        cv2.rectangle(img, (CARD[0], CARD[1]), (CARD[2], CARD[3]), (225, 225, 225), 2)
        img = draw_text(img, "关闭", (CARD[2] - 120, CARD[1] + 26), 30, (130, 130, 130), font)
        cv2.rectangle(img, (CARD[0] + 40, CARD[1] + 30), (CARD[0] + 200, CARD[1] + 88),
                      (60, 190, 120), -1)
        img = draw_text(img, "多选题" if self.qtype == "multi" else "单选题",
                        (CARD[0] + 52, CARD[1] + 36), 30, (255, 255, 255), font)
        img = draw_text(img, self.stem, (CARD[0] + 44, STEM_Y), 36, (30, 30, 30), font)

        for i, body in enumerate(self.options):
            cy = OPT_Y0 + i * OPT_GAP
            letter = self.letters[i]
            fill, ring, fg = (240, 240, 240), (200, 200, 200), (90, 90, 90)

            if self.qtype == "multi" and letter in self.selected:
                # 已勾选（未判定）：品牌蓝，不在绿/红色相范围内
                fill = ring = (230, 150, 70)
                fg = (255, 255, 255)

            if self.mode == "color":
                if self.revealed and i in self.correct:
                    fill = ring = (90, 190, 70)      # 揭晓正确项：绿
                    fg = (255, 255, 255)
                if i in self.wrong_pick:
                    fill = ring = (70, 90, 235)      # 选错的那项：橙红
                    fg = (255, 255, 255)

            cv2.circle(img, (BADGE_X, cy), 34, fill, -1)
            cv2.circle(img, (BADGE_X, cy), 34, ring, 2)
            img = draw_text(img, letter, (BADGE_X - 13, cy - 24), 34, fg, font)
            img = draw_text(img, body, (BODY_X, cy - 26), 38, (40, 40, 40), font)

        if self.qtype == "multi":
            # 提交按钮（只有它有「提交」二字，避免和其他文案撞车）
            cv2.rectangle(img, (330, 1050), (570, 1120), (60, 150, 220), -1)
            img = draw_text(img, "提交", (400, 1060), 36, (255, 255, 255), font)
        else:
            img = draw_text(img, "上一题", (CARD[0] + 60, CARD[3] - 90), 30, (150, 150, 150), font)
            img = draw_text(img, "1/1", (W // 2 - 20, CARD[3] - 90), 30, (150, 150, 150), font)
            img = draw_text(img, "下一题", (CARD[2] - 170, CARD[3] - 90), 30, (60, 150, 220), font)

        if self.mode == "text" and self.revealed:
            hint = "答题错误" + "正确答案：" + self.letters[min(self.correct)]
            img = draw_text(img, hint, (CARD[0] + 44, CARD[3] - 170), 34, (200, 60, 60), font)
            img = draw_text(img, hint, (CARD[0] + 44, CARD[3] - 170), 34, (200, 60, 60), font)
        return img

    # ---------------- 交互 ---------------- #
    def option_at(self, x: int, y: int):
        for i in range(len(self.options)):
            cy = OPT_Y0 + i * OPT_GAP
            if abs(y - cy) <= 55:
                return i
        return None

    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))
        if not self.open or self.inert:
            return

        if self.qtype == "multi":
            if 1050 <= y <= 1120 and 330 <= x <= 570:      # 提交
                self._submit()
                return
            i = self.option_at(x, y)
            if i is None:
                return
            # 揭晓后仍允许重新勾选（知到可以改选后再次提交）
            letter = self.letters[i]
            if letter in self.selected:
                self.selected.discard(letter)
            else:
                self.selected.add(letter)
            return

        # 单选：点一下立即判定
        i = self.option_at(x, y)
        if i is None:
            return
        picked = self.letters[i]
        if picked in {self.letters[j] for j in self.correct}:
            self.open = False                              # 答对，弹窗关闭
            return
        if self.revealed:
            return
        self.wrong_pick = {i}
        if self.mode != "silent":
            self.revealed = True

    def _submit(self) -> None:
        if self.selected == {self.letters[j] for j in self.correct}:
            self.open = False
            return
        self.wrong_pick = set()
        if self.mode != "silent":
            self.revealed = True


class FakeBackend:
    """模拟后端。drop_global=True 时吞掉全局点击（复现 UIPI/遮挡导致的「点了没反应」）。"""

    name = "fake"

    def __init__(self, screen: Screen, drop_global: bool = False) -> None:
        self.screen = screen
        self.drop_global = drop_global
        self.global_attempts = 0
        self.message_hits = 0

    def attach(self) -> bool:
        return True

    def focus(self) -> bool:
        return not self.drop_global

    def region(self):
        from capture import Rect

        return Rect(0, 0, W, H)

    def grab(self):
        return self.screen.render()

    # -------- 新增接口：与真实后端保持一致 -------- #
    def target_pid(self) -> int:
        return 0

    def owns(self, hwnd: int) -> bool:
        return True

    def window_at(self, sx: int, sy: int) -> int:
        return 1

    def hit_ok(self, sx: int, sy: int) -> bool:
        return not self.drop_global

    def hit_report(self, sx: int, sy: int) -> str:
        return "fake 遮挡" if self.drop_global else "fake 命中"

    def force_front(self) -> bool:
        return not self.drop_global

    def click_global(self, x: int, y: int) -> bool:
        self.global_attempts += 1
        if self.drop_global:
            return True          # 关键：返回成功但界面毫无变化
        self.screen.click(x, y)
        return True

    def click_message(self, x: int, y: int) -> bool:
        self.message_hits += 1
        self.screen.click(x, y)
        return True

    def click(self, x: int, y: int) -> bool:
        return self.click_global(x, y)

    def close(self) -> None:
        pass


def make_cfg(tmp: str):
    cfg = load_config(None)
    cfg["dry_run"] = False
    cfg["runtime"]["screenshot_on_error"] = False
    cfg["runtime"]["beep"] = False
    cfg["_paths"]["logs"] = os.path.join(tmp, "logs")
    os.makedirs(cfg["_paths"]["logs"], exist_ok=True)
    # 加速：真实值留给正式运行，测试只要逻辑对
    cfg["answer"]["feedback"].update({"settle": 0.05, "watch": 1.6, "poll": 0.12, "ocr_every": 1,
                                      "debug": False})
    cfg["action"].update({"delay_before_click": [0, 0], "delay_after_option": [0, 0],
                          "after_click_wait": 0.2, "click_jitter_px": 0, "max_option_rounds": 4,
                          "multi_rounds": 6})
    cfg["click"].update({"verify_wait": 0.05, "verify_changed_px": 20, "keep_front_seconds": 0})
    cfg["answer"]["fallback"] = "pause_and_alert"
    cfg["answer"]["fallback"] = "none"                # 测试里别触发 90 秒等待
    return cfg


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def run_case(name, screen: Screen, tmp: str, expect_source: str, expect_ok: bool,
             drop_global: bool = False) -> bool:
    print(f"\n{'-' * 62}\n场景：{name}")
    cfg = make_cfg(tmp)
    log = setup_logging(cfg)
    backend = FakeBackend(screen, drop_global=drop_global)
    w = mainmod.Watcher(cfg, log, backend=backend)
    w._size = (W, H)

    cap = Capture()
    logging.getLogger("zhidao.event").addHandler(cap)

    from ocr_q import parse_quiz  # noqa: E402

    quiz = parse_quiz(w.ocr.read(screen.render()))
    if quiz is None:
        print("  [FAIL] 解析不出题目")
        logging.getLogger("zhidao.event").removeHandler(cap)
        return False

    before = (w.answered, w.failed)
    try:
        if quiz.qtype == "multi":
            w._handle_quiz_multi(quiz, screen.render())
        else:
            w._handle_quiz_feedback(quiz, screen.render())
    finally:
        logging.getLogger("zhidao.event").removeHandler(cap)

    answered = w.answered - before[0]
    failed = w.failed - before[1]
    ok = (answered == 1) if expect_ok else (failed == 1)
    if expect_source != "-":
        got = any(expect_source in line for line in cap.lines)
        ok = ok and got
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] answered={answered} failed={failed} 点击次数={len(screen.clicks)}"
          f" 全局注入={backend.global_attempts} 消息注入={backend.message_hits}")
    for line in cap.lines:
        print(f"    · {line[:110]}")
    return ok


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="zhidao_selftest_")
    # 打桩：绝不能真的向系统发送回车
    mainmod.Watcher._press_enter = staticmethod(lambda: None)

    results = []
    try:
        results.append(run_case(
            "[1] 单选 · 颜色高亮纠正", Screen(correct=(2,), mode="color"), tmp,
            "feedback-highlight", True))
        results.append(run_case(
            "[2] 单选 · 只有文案提示", Screen(correct=(2,), mode="text"), tmp,
            "feedback-highlight", True))
        results.append(run_case(
            "[3] 单选 · 全无反馈（穷举后转人工）", Screen(correct=(1,), inert=True), tmp, "-", False))
        results.append(run_case(
            "[4] 多选 · 标绿后重勾", Screen(qtype="multi", correct=(0, 2), mode="color"), tmp,
            "multi-highlight", True))
        # 复现「点击成功返回但界面无变化」（UIPI 拦截 / 窗口被遮挡）→ 必须自动降级到消息级点击
        results.append(run_case(
            "[5] 单选 · 全局点击被吞掉 → 消息级兜底", Screen(correct=(2,), mode="text"), tmp,
            "feedback-highlight", True, drop_global=True))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 62)
    if all(results):
        print(f"全部通过 ✅  {len(results)} 个闭环场景")
        return 0
    print(f"失败 {results.count(False)} / {len(results)} 个场景")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

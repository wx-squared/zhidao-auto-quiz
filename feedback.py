# -*- coding: utf-8 -*-
"""答题反馈判定 —— 不看知识，只看界面。

知到的弹题有个很好用的特性：随便点一个选项，错了会标红/提示，
同时把正确选项高亮出来（通常是绿色），点它就能过。

所以判定手段是两层：
  1. 颜色：HSV 掩膜 → 连通域 → 按竖直方向归属到某个选项行
     —— 全宽高亮背景、左侧小对勾图标都能吃
  2. 文案：OCR 关键词（回答正确 / 回答错误 / 正确答案：B）
颜色为主，文案为辅；两者都拿不到就返回 unknown，交给上层换一个选项再试。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class OptionState:
    green: float = 0.0        # 强色（深绿徽标/深绿行）覆盖率 0~1
    red: float = 0.0          # 强色
    green_pale: float = 0.0   # 淡色（浅绿底纹）覆盖率，需更高阈值才算命中
    red_pale: float = 0.0

    def __str__(self) -> str:
        return f"G{self.green:.2f}/R{self.red:.2f}/g{self.green_pale:.2f}/r{self.red_pale:.2f}"


def green_score(st: OptionState, cfg: Dict[str, Any]) -> float:
    """绿色强度：强色达标取强色覆盖率，否则看淡色是否铺满整行。"""
    hit = float(cfg["hit_threshold"])
    pale_hit = float(cfg.get("pale_hit_threshold", 0.6))
    if st.green >= hit:
        return st.green
    return st.green_pale if st.green_pale >= pale_hit else 0.0


def red_score(st: OptionState, cfg: Dict[str, Any]) -> float:
    hit = float(cfg["hit_threshold"])
    pale_hit = float(cfg.get("pale_hit_threshold", 0.6))
    if st.red >= hit:
        return st.red
    return st.red_pale if st.red_pale >= pale_hit else 0.0


def is_marked(st: OptionState, cfg: Dict[str, Any]) -> bool:
    """该选项是否处于「被选中/被标记」状态（绿或红任一命中）。"""
    return green_score(st, cfg) > 0 or red_score(st, cfg) > 0


@dataclass
class Feedback:
    status: str                       # closed | correct | wrong | unknown
    correct_index: Optional[int] = None
    note: str = ""
    states: List[OptionState] = None  # type: ignore[assignment]

    def __str__(self) -> str:
        idx = "-" if self.correct_index is None else str(self.correct_index)
        return f"{self.status}(correct_idx={idx}) {self.note}"


def _hue_mask(hsv: np.ndarray, ranges: Sequence[Sequence[int]], sat_min: int, val_min: int) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for item in ranges:
        lo, hi = int(item[0]), int(item[1])
        lower = np.array([lo, sat_min, val_min], dtype=np.uint8)
        upper = np.array([hi, 255, 255], dtype=np.uint8)
        mask |= cv2.inRange(hsv, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _blobs(mask: np.ndarray, min_area: float) -> List[Tuple[int, int, int, int, int]]:
    total, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: List[Tuple[int, int, int, int, int]] = []
    for i in range(1, total):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= min_area and w >= 8 and h >= 6:
            out.append((x, y, w, h, area))
    out.sort(key=lambda b: -b[4])
    return out[:12]


def analyze_options(
    frame: np.ndarray,
    options: Sequence[Any],
    cfg: Dict[str, Any],
) -> Tuple[List[OptionState], List[Tuple[int, int, int, int, int]], List[Tuple[int, int, int, int, int]]]:
    """返回 (每行状态, 绿色块, 红色块)。options 只需有 .y / .h 属性。

    强色 / 淡色分两档：深绿徽标（S≈180）和浅绿底纹（S≈12）都是真实存在的
    界面形态，用单一 sat_min 必然漏掉一种。淡色档要求更高的覆盖率，
    因为浅色底纹是整行铺满的，而徽标只占一小块。
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat_min, val_min = int(cfg["sat_min"]), int(cfg["val_min"])
    sat_pale = int(cfg.get("sat_min_pale", 12))
    val_pale = int(cfg.get("val_min_pale", 150))

    min_area = max(60.0, float(h * w) * float(cfg["min_area_ratio"]))
    pad = int(cfg["row_pad"])
    min_cover = float(cfg["min_cover"])

    # 淡色档用低饱和阈值建掩膜，再按每个连通域的实测平均饱和度分成强/淡
    pale_green = _hue_mask(hsv, cfg["green_hue"], sat_pale, val_pale)
    pale_red = _hue_mask(hsv, cfg["red_hue"], sat_pale, val_pale)

    def split(mask) -> Tuple[list, list]:
        """把连通域按平均饱和度拆成 (强色块, 淡色块)。"""
        strong, pale = [], []
        for blob in _blobs(mask, 60.0):
            bx, by, bw, bh, area = blob
            patch = hsv[max(0, by):by + bh, max(0, bx):bx + bw]
            if patch.size == 0:
                continue
            sub = mask[max(0, by):by + bh, max(0, bx):bx + bw]
            sat_vals = patch[..., 1][sub > 0]
            if sat_vals.size == 0:
                continue
            mean_sat = float(sat_vals.mean())
            (strong if mean_sat >= sat_min else pale).append(blob)

        def big(blobs):
            return [b for b in blobs if b[4] >= min_area]

        return big(strong), big(pale)

    green_strong, green_pale = split(pale_green)
    red_strong, red_pale = split(pale_red)

    states = [OptionState() for _ in options]

    def assign(blobs, attr: str) -> None:
        for (bx, by, bw, bh, _area) in blobs:
            best_i, best_ov = -1, 0.0
            for i, opt in enumerate(options):
                y0 = max(0, int(opt.y) - pad)
                y1 = min(h, int(opt.y) + int(opt.h) + pad)
                ov = max(0.0, min(float(by + bh), float(y1)) - max(float(by), float(y0)))
                if ov > best_ov:
                    best_i, best_ov = i, ov
            if best_i < 0 or best_ov <= 0:
                continue
            cover = best_ov / max(1.0, float(bh))
            if cover < min_cover:
                continue
            cur = getattr(states[best_i], attr)
            setattr(states[best_i], attr, max(cur, cover))

    assign(green_strong, "green")
    assign(red_strong, "red")
    assign(green_pale, "green_pale")
    assign(red_pale, "red_pale")
    return states, green_strong + green_pale, red_strong + red_pale


def judge(states: List[OptionState], cfg: Dict[str, Any]) -> Feedback:
    correct_index: Optional[int] = None
    for i, st in enumerate(states):
        gs = green_score(st, cfg)
        if gs > 0 and gs >= red_score(st, cfg):
            correct_index = i
            break

    if correct_index is not None:
        status = "correct"
    elif any(red_score(st, cfg) > 0 for st in states):
        status = "wrong"
    else:
        status = "unknown"

    note = "行状态=" + ",".join(str(s) for s in states)
    return Feedback(status=status, correct_index=correct_index, note=note, states=list(states))


def debug_image(
    frame: np.ndarray,
    options: Sequence[Any],
    states: List[OptionState],
    green_blobs,
    red_blobs,
) -> np.ndarray:
    """把判定依据画出来：绿框=检出绿色块，红框=红色块，黄框=选项行带。"""
    canvas = frame.copy()
    for i, opt in enumerate(options):
        cv2.rectangle(canvas, (int(opt.x) - 6, int(opt.y) - 10),
                      (int(opt.x + opt.w) + 6, int(opt.y + opt.h) + 10), (0, 200, 255), 1)
        cv2.putText(canvas, str(states[i]), (max(0, int(opt.x) - 4), max(12, int(opt.y) - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
    for (x, y, w, h, _a) in green_blobs:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for (x, y, w, h, _a) in red_blobs:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return canvas


# --------------------------------------------------------------------------- #
# 文案辅判
# --------------------------------------------------------------------------- #
CORRECT_WORDS = (
    "答题正确", "回答正确", "回答对了", "答对了", "完全正确", "答案正确", "恭喜答对",
)
WRONG_WORDS = (
    "答题错误", "回答错误", "回答错了", "答错了", "答案错误", "再想想", "重新作答", "回答有误",
)
ANSWER_HINT = ("正确答案", "答案是", "正确选项")

_LETTER_AFTER_HINT = re.compile(r"(?:正确答案|答案是|正确选项)[^A-Ha-h]{0,6}([A-Ha-h])")


def parse_text_signals(text: str) -> Tuple[Optional[str], Optional[str]]:
    """从整屏 OCR 文本中提取 (状态, 正确答案字母)。状态: correct|wrong|None。"""
    if not text:
        return None, None
    compact = re.sub(r"[\s\u3000]", "", text)
    letter = None
    m = _LETTER_AFTER_HINT.search(compact)
    if m:
        letter = m.group(1).upper()

    if any(word in compact for word in CORRECT_WORDS):
        return "correct", letter
    if any(word in compact for word in WRONG_WORDS) or letter:
        return "wrong", letter
    return None, letter

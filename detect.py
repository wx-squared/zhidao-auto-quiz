# -*- coding: utf-8 -*-
"""模板匹配检测 + 廉价帧差门控（决定是否需要跑 OCR）。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Match:
    name: str
    score: float
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> Tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def __str__(self) -> str:
        return f"<{self.name} score={self.score:.3f} at ({self.x},{self.y},{self.w}x{self.h})>"


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """cv2.imread 在中文路径下会失败，用 numpy 兜底。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


class TemplateDetector:
    """所有模板加载一次，灰度预计算；find() 内部多尺度搜索取最高分。"""

    NAMES = ("popup", "play", "finished", "confirm", "pause")

    def __init__(self, cfg: Dict[str, Any], log) -> None:
        self.log = log
        self.thresholds: Dict[str, float] = dict(cfg["detect"]["thresholds"])
        self.scales: Tuple[float, ...] = tuple(cfg["detect"].get("scales") or (1.0,))
        tdir = cfg["_paths"]["templates"]

        self._gray: Dict[str, np.ndarray] = {}
        for name in self.NAMES:
            path = os.path.join(tdir, f"{name}.png")
            if not os.path.exists(path):
                continue
            img = imread_unicode(path)
            if img is None:
                self.log.warning("模板读取失败：%s", path)
                continue
            self._gray[name] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if self._gray:
            self.log.info("已加载模板：%s", ", ".join(sorted(self._gray)))
        else:
            self.log.warning("templates/ 下没有任何模板，弹窗只能靠 OCR 兜底识别")

    def exists(self, name: str) -> bool:
        return name in self._gray

    def find(self, frame: np.ndarray, name: str) -> Optional[Match]:
        tpl = self._gray.get(name)
        if tpl is None or frame is None:
            return None
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        best: Optional[Tuple[float, Tuple[int, int], Tuple[int, int]]] = None
        for scale in self.scales:
            if abs(scale - 1.0) < 1e-6:
                cur = tpl
            else:
                cur = cv2.resize(tpl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if cur.shape[0] > gray.shape[0] or cur.shape[1] > gray.shape[1]:
                continue
            res = cv2.matchTemplate(gray, cur, cv2.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
            if best is None or max_v > best[0]:
                best = (float(max_v), max_l, (cur.shape[1], cur.shape[0]))

        if best is None:
            return None
        score, (x, y), (w, h) = best
        if score < self.thresholds.get(name, 0.85):
            return None
        return Match(name, score, x, y, w, h)

    def find_any(self, frame: np.ndarray, names: List[str]) -> Optional[Match]:
        for name in names:
            hit = self.find(frame, name)
            if hit:
                return hit
        return None


class FrameGate:
    """中心区域缩略图差分。返回 True 表示画面有实质变化，值得跑一次 OCR。"""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.ratio = float(cfg["detect"]["diff_ratio"])
        self.prev: Optional[np.ndarray] = None

    def changed(self, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        crop = frame[int(h * 0.12):int(h * 0.92), int(w * 0.08):int(w * 0.92)]
        if crop.size == 0:
            return False
        small = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (160, 90))
        if self.prev is None:
            self.prev = small
            return True
        diff = float(np.mean(cv2.absdiff(small, self.prev))) / 255.0
        self.prev = small
        return diff >= self.ratio

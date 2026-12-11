# -*- coding: utf-8 -*-
"""OCR + 弹题结构化解析。

知到竖屏弹题的真实排版（2026-12 实测）：
    ┌──────────────────────────────┐
    │ 单选题                   关闭 │   ← 类型标签（绿）+ 右上角关闭
    │ 粟特人在华传播的宗教不包括：   │   ← 题干
    │ Ⓐ  祆教                      │   ← 圆形字母徽标 + 独立文字
    │ Ⓑ  佛教                      │
    │ Ⓒ  摩尼教                    │
    │ Ⓓ  景教                      │
    │      上一题  1/1  下一题      │
    └──────────────────────────────┘

注意：徽标和文字是两个独立文本框，中间**没有**「、」「.」这类标点，
所以解析器按优先级分四路降级：
    ① A、xxx / (A) xxx   —— 带标点的标准排版
    ② Ⓐ + 同行右侧文本   —— 本弹窗的排版（关键）
    ③ A 祆教            —— OCR 把徽标和文字黏成一个框
    ④ 正确 / 错误        —— 判断题
拿不到结构就返回 None，由上层判断是不是普通提示框。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2

# ① 带标点：A、xxx / (A) xxx / A. xxx / A: xxx
OPT_RE = re.compile(r"^\s*[\(（\[【]?\s*([A-Ha-h])\s*[\)）\]】]?\s*[、\.．,，:：]\s*(.+)$")

# ② 纯字母徽标：A / (A) / （A）
BADGE_RE = re.compile(r"^\s*[\(（\[【]?\s*([A-Ha-h])\s*[\)）\]】]?\s*$")

# ③ 黏连：A 祆教 / A.祆教 / (A)祆教
MERGED_RE = re.compile(r"^\s*[\(（\[【]?\s*([A-Ha-h])\s*[\)）\]】]?\s*[、\.．,，:：]?\s*([\u4e00-\u9fa5].+)$")

# 题干前缀噪声
TAG_RE = re.compile(
    r"(单选题|多选题|判断题|不定项选择题|不定项|第\s*[0-9一二三四五六七八九十]+\s*题|\d+\s*分|[（(]\s*\d+\s*分\s*[)）])"
)

CONFIRM_WORDS = (
    "确定", "确认", "提交", "关闭", "我知道了", "知道了", "继续播放",
    "继续观看", "提交答案", "下一题", "确定提交", "开始答题",
)

_JUDGE_POS_EXACT = {"正确", "对", "√", "是的", "是", "TRUE", "T", "YES", "Y", "A"}
_JUDGE_NEG_EXACT = {"错误", "错", "×", "不对", "不是", "否", "FALSE", "F", "NO", "N", "B"}


def norm_text(text: str) -> str:
    """题库比对用的归一化：去空白、去标点、统一小写。"""
    if not text:
        return ""
    out = text.lower()
    out = re.sub(r"[\s\u3000]+", "", out)
    out = re.sub(r"[，。．\.、,；;：:！!？\?（）\(\)\[\]【】\"“”'‘’\-—_/\\|~]+", "", out)
    return out


def judge_family(text: str) -> Optional[str]:
    """把「正确/对/√/A」这类归一到 正确 / 错误 两个族。"""
    if not text:
        return None
    compact = re.sub(r"[\s\u3000。.、,，]", "", str(text)).upper()
    if not compact:
        return None
    if compact in _JUDGE_POS_EXACT:
        return "正确"
    if compact in _JUDGE_NEG_EXACT:
        return "错误"
    if len(compact) <= 8:
        if any(word in compact for word in ("正确", "√")):
            return "正确"
        if any(word in compact for word in ("错误", "×", "不对")):
            return "错误"
    return None


@dataclass
class OcrLine:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float = 1.0

    @property
    def center(self) -> Tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2


@dataclass
class Option:
    letter: str
    text: str
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> Tuple[int, int]:
        # 点偏左一点：落在整行背景上，又不会压到徽标圆圈
        px = self.x + min(int(self.w * 0.35), max(30, self.w // 4))
        return px, self.y + self.h // 2


@dataclass
class Quiz:
    stem: str
    options: List[Option]
    qtype: str = "single"          # single | multi | judge
    raw: List[str] = field(default_factory=list)

    def letters(self) -> List[str]:
        return [o.letter for o in self.options]

    def index_of_letter(self, letter: Optional[str]) -> Optional[int]:
        if not letter:
            return None
        for i, opt in enumerate(self.options):
            if opt.letter == letter:
                return i
        return None


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
class OcrEngine:
    """RapidOCR（onnxruntime，离线）。

    会把「右侧工具条 / 顶部标题栏」先涂白再识别：那些区域里的
    「全屏/旋转/关闭/隐身」以及调字体的 `A` 图标，会被解析器误当成
    按钮和选项徽标，是实测踩过的坑（工具条里的 A 图标一度被认成选项 A）。
    """

    def __init__(self, cfg: Dict[str, Any], log) -> None:
        self.cfg = cfg
        self.log = log
        self.min_conf = float(cfg["ocr"]["min_conf"])
        self._engine = None
        self._masks = self._build_masks(cfg)
        # 底部固定栏（问答/资料/缓存 + 免责声明）：识别结果里整条丢弃。
        # 这是「点选项点到问答」事故的根因——下载图标被读成字母 G 当徽标，
        # 免责声明被补成选项 H，一点就弹出问答面板。
        self._bottom_bar = (cfg.get("layout") or {}).get("bottom_bar_region") or [0.0, 0.86, 1.0, 1.0]

    def _in_bottom_bar(self, line: OcrLine, frame_h: int) -> bool:
        rect = self._bottom_bar
        if not rect or not frame_h:
            return False
        ny = line.cy / float(frame_h)
        return float(rect[1]) <= ny <= float(rect[3])

    @staticmethod
    def _build_masks(cfg: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
        """收集要涂白的归一化矩形：ocr.mask_regions 显式指定优先，否则用 layout 的安全区。"""
        explicit = (cfg.get("ocr") or {}).get("mask_regions")
        if explicit:
            return [tuple(float(v) for v in r) for r in explicit]
        out = []
        layout = cfg.get("layout") or {}
        for key in ("toolbar_region", "title_region"):
            rect = layout.get(key)
            if rect:
                out.append(tuple(float(v) for v in rect))
        return out

    def _apply_masks(self, frame: np.ndarray) -> np.ndarray:
        if not self._masks:
            return frame
        h, w = frame.shape[:2]
        out = frame.copy()
        for (x0, y0, x1, y1) in self._masks:
            cv2.rectangle(
                out,
                (int(x0 * w), int(y0 * h)),
                (int(x1 * w) - 1, int(y1 * h) - 1),
                (255, 255, 255),
                -1,
            )
        return out

    def _lazy(self):
        if self._engine is not None:
            return self._engine
        engine = None
        try:
            from rapidocr_onnxruntime import RapidOCR
            engine = RapidOCR()
        except Exception:
            try:
                from rapidocr import RapidOCR  # 新版包名
                engine = RapidOCR()
            except Exception as exc:
                self.log.error("OCR 引擎加载失败（pip install rapidocr-onnxruntime）：%s", exc)
                raise
        self._engine = engine
        self.log.info("OCR 引擎就绪")
        return engine

    @staticmethod
    def _normalize_result(res) -> list:
        if isinstance(res, tuple):
            res = res[0]
        if res is None:
            return []
        if hasattr(res, "txts") and getattr(res, "txts") is not None:
            return list(zip(res.boxes, res.txts, res.scores))
        try:
            return list(res)
        except TypeError:
            return []

    def read(self, frame: np.ndarray) -> List[OcrLine]:
        if frame is None or frame.size == 0:
            return []
        engine = self._lazy()
        frame = self._apply_masks(frame)
        try:
            raw = engine(frame)
        except Exception as exc:
            self.log.warning("OCR 推理异常：%s", exc)
            return []

        lines: List[OcrLine] = []
        for item in self._normalize_result(raw):
            try:
                box, text, conf = item[0], item[1], item[2]
            except Exception:
                continue
            text = str(text).strip()
            if not text or float(conf) < self.min_conf:
                continue
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            lines.append(
                OcrLine(
                    text=text,
                    x=int(min(xs)),
                    y=int(min(ys)),
                    w=int(max(xs) - min(xs)),
                    h=int(max(ys) - min(ys)),
                    conf=float(conf),
                )
            )
        # 按 y 轴粗分桶再按 x 排序：保证同一行的徽标与文字相邻
        lines.sort(key=lambda l: (l.y // 16, l.x))
        frame_h = frame.shape[0] if frame is not None else 0
        return [l for l in lines if not self._in_bottom_bar(l, frame_h)]

    def read_scaled(self, frame: np.ndarray, scale: float) -> List[OcrLine]:
        """放大后识别，再把坐标换算回原图。小字号漏检时靠这招捞回来。"""
        if scale == 1.0:
            return self.read(frame)
        big = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        lines = self.read(big)
        inv = 1.0 / scale
        for line in lines:
            line.x = int(line.x * inv)
            line.y = int(line.y * inv)
            line.w = max(1, int(line.w * inv))
            line.h = max(1, int(line.h * inv))
        return lines

    def read_quiz(self, frame: np.ndarray, retry_scale: float = 1.5):
        """读取并解析成题目；解析失败且画面确实像弹题时，放大重试一次。

        实测：小字号选项（尤其「对/错」这种单字）会整行漏检，
        放大 1.5 倍基本都能捞回来，代价约 +0.5 秒，只发生在失败路径上。
        """
        lines = self.read(frame)
        frame_h = frame.shape[0] if frame is not None else None
        quiz = parse_quiz(lines, frame_h)
        if quiz is not None:
            return lines, quiz

        if retry_scale and retry_scale > 1.0 and dialog_state(lines) == "quiz":
            self.log.debug("解析失败但像弹题，按 %.1fx 放大重试", retry_scale)
            big_lines = self.read_scaled(frame, retry_scale)
            big_quiz = parse_quiz(big_lines, frame_h)
            if big_quiz is not None:
                self.log.info("放大 %.1fx 后解析成功", retry_scale)
                return big_lines, big_quiz
        return lines, None


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def _clean_stem(text: str) -> str:
    text = TAG_RE.sub("", text or "")
    # 卡片右上角的「关闭」会被 OCR 归到题干前面，剔掉
    text = re.sub(r"^[\s:：·\-—]*[\(（]?关闭[\)）]?[\s:：·\-—]*", "", text)
    text = re.sub(r"^[\s:：·\-—]*[\(（]?返回[\)）]?[\s:：·\-—]*", "", text)
    text = re.sub(r"[\s\u3000]+", " ", text)
    return text.strip(" :：-—·。.\t")


def _qtype_of(joined: str, default: str = "single") -> str:
    if "多选" in joined or "不定项" in joined:
        return "multi"
    return default


# 页脚/按钮/题型标签：不能当成选项文字
NOISE_WORDS = {
    "上一题", "下一题", "提交", "提交答案", "确定", "确认", "关闭", "取消", "返回",
    "继续", "继续播放", "答题卡", "收藏", "举报", "纠错", "单选题", "多选题",
    "判断题", "不定项选择题", "不定项", "答题正确", "答题错误", "回答正确", "回答错误",
    "我知道了",
}
_NOISE_RE = re.compile(r"^[\d\s/]{1,7}$")          # 1/1、2/4 这类页码
_NOISE_FRAG_RE = re.compile(r"^(正确答案|你的答案|答案解析|回答正确|回答错误|答题正确|答题错误)")


def _is_noise(text: str) -> bool:
    """页脚按钮、页码、题型标签、反馈文案 —— 都不能算选项文字。"""
    t = text.strip().replace(" ", "")
    if not t:
        return True
    if t in NOISE_WORDS:
        return True
    if BADGE_RE.match(t):
        return True
    if _NOISE_RE.match(t):
        return True
    if _NOISE_FRAG_RE.match(t):
        return True
    if TAG_RE.fullmatch(t):
        return True
    return False


def _parse_punct_options(items: List[OcrLine], joined: str) -> Optional[Quiz]:
    pairs = []
    for idx, line in enumerate(items):
        m = OPT_RE.match(line.text)
        if m and len(m.group(2).strip()) >= 1:
            pairs.append((idx, m.group(1).upper(), m.group(2).strip(), line))
    if len(pairs) < 2:
        return None
    letters = [p[1] for p in pairs]
    if len(set(letters)) != len(letters):
        return None
    first = pairs[0][0]
    stem = _clean_stem("".join(l.text for l in items[:first]))
    options = [Option(letter, body, ln.x, ln.y, ln.w, ln.h) for _i, letter, body, ln in pairs]
    return Quiz(stem=stem, options=options, qtype=_qtype_of(joined), raw=[l.text for l in items])


def _parse_badge_options(items: List[OcrLine], joined: str) -> Optional[Quiz]:
    """按「行聚类 + 列对齐」切选项，徽标只作校验、不作前提。

    实测两个坑：
      ① OCR 经常漏掉单个徽标（真机上 B 的圆圈就没识别出来），
         所以不能要求「每个选项都有徽标」；
      ② 只识别到一个徽标时，若用「首徽标~末徽标」圈定范围，区块会塌成一行。
    改用「以首个徽标行的文字 x 为列基准，向下找同列的连续行」。
    """
    badges = [(m.group(1).upper(), line) for line in items for m in [BADGE_RE.match(line.text)] if m]
    if not badges:
        return None

    heights = [b[1].h for b in badges if b[1].h > 0] or [40]
    tol = max(16, int(np.median(heights) * 0.9))

    rows: List[Dict[str, Any]] = []
    for idx, line in sorted(enumerate(items), key=lambda p: p[1].cy):
        for row in rows:
            if abs(row["cy"] - line.cy) <= tol:
                row["items"].append((idx, line))
                row["cy"] = int(np.mean([l.cy for _i, l in row["items"]]))
                break
        else:
            rows.append({"cy": line.cy, "items": [(idx, line)]})
    rows.sort(key=lambda r: r["cy"])

    badge_ids = {id(b[1]) for b in badges}

    def row_badge(row) -> Optional[str]:
        for _i, ln in row["items"]:
            m = BADGE_RE.match(ln.text)
            if m:
                return m.group(1).upper()
        return None

    def row_body(row) -> Optional[OcrLine]:
        cands = []
        for _i, ln in row["items"]:
            if id(ln) in badge_ids:
                continue
            if not ln.text.strip() or _is_noise(ln.text.strip()):
                continue
            cands.append(ln)
        if not cands:
            return None
        return min(cands, key=lambda l: l.x)

    first_row = next((i for i, r in enumerate(rows) if row_badge(r)), None)
    if first_row is None:
        return None

    ref_h = max(
        [ln.h for r in rows[first_row:] for _i, ln in r["items"] if ln.h > 0] or [30]
    )
    ref_h = min(ref_h, 60)
    col_tol = max(45, int(ref_h * 1.4))
    max_gap = max(int(ref_h * 3.4), 150)

    block: List[Tuple[Optional[str], OcrLine]] = []
    col_x: Optional[int] = None
    prev_cy: Optional[int] = None

    for row in rows[first_row:]:
        badge = row_badge(row)
        body = row_body(row)
        if body is None and badge is None:
            if block:
                break
            continue

        gap = None if prev_cy is None else row["cy"] - prev_cy
        # 有徽标的行一定是选项，允许更大的行距；没徽标的行必须贴着上一行同列
        if gap is not None and gap > max_gap and badge is None:
            break

        if body is None:
            # 徽标在、文字没识别出来（实测 B 的圆圈和 A 的「对」都可能漏）：
            # 直接把徽标本身当点击目标——徽标一定在整行的可点区域里
            line = next(ln for _i, ln in row["items"] if BADGE_RE.match(ln.text))
            block.append((badge, line))
            prev_cy = row["cy"]
            continue

        if col_x is None:
            col_x = body.x
        elif abs(body.x - col_x) > col_tol:
            if block:
                break
            continue

        block.append((badge, body))
        prev_cy = row["cy"]
        if len(block) >= 8:
            break

    if len(block) < 2:
        return None

    seq = "ABCDEFGH"
    used: set = set()
    picked: List[Tuple[str, OcrLine]] = []
    cursor = 0
    for letter, body in block:
        if letter:
            used.add(letter)
            picked.append((letter, body))
            if letter in seq:
                cursor = seq.index(letter) + 1
        else:
            while cursor < len(seq) and seq[cursor] in used:
                cursor += 1
            if cursor >= len(seq):
                continue
            picked.append((seq[cursor], body))
            used.add(seq[cursor])
            cursor += 1

    if len(picked) < 2 or len({p[0] for p in picked}) != len(picked):
        return None

    # 题干：首个徽标行之前的全部文本
    first_cy = rows[first_row]["cy"]
    stem_lines: List[str] = []
    for row in rows:
        if row["cy"] >= first_cy - tol:
            break
        for _i, ln in sorted(row["items"], key=lambda p: p[1].x):
            stem_lines.append(ln.text)
    stem = _clean_stem("".join(stem_lines))
    if not stem:
        return None

    qtype = _qtype_of(joined)
    if qtype == "single" and len(picked) == 2 and ("判断" in joined):
        qtype = "judge"

    options = [Option(letter, body.text.strip(), body.x, body.y, body.w, body.h) for letter, body in picked]
    return Quiz(stem=stem, options=options, qtype=qtype, raw=[l.text for l in items])


def _parse_merged_options(items: List[OcrLine], joined: str) -> Optional[Quiz]:
    """OCR 把徽标与文字黏成一个框：A 祆教 / (A)祆教。"""
    pairs = []
    for idx, line in enumerate(items):
        if BADGE_RE.match(line.text):
            continue
        m = MERGED_RE.match(line.text)
        if m and len(m.group(2).strip()) >= 1:
            pairs.append((idx, m.group(1).upper(), m.group(2).strip(), line))
    if len(pairs) < 2:
        return None
    letters = [p[1] for p in pairs]
    if len(set(letters)) != len(letters):
        return None
    first = pairs[0][0]
    stem = _clean_stem("".join(l.text for l in items[:first]))
    if not stem:
        return None
    options = [Option(letter, body, ln.x, ln.y, ln.w, ln.h) for _i, letter, body, ln in pairs]
    return Quiz(stem=stem, options=options, qtype=_qtype_of(joined), raw=[l.text for l in items])


def _parse_judge(items: List[OcrLine], joined: str) -> Optional[Quiz]:
    """判断题：两行短文本各自能归一到「正确/错误」。

    必须排除裸字母 A/B —— 工具条里「调字体」的 A 图标、以及选项徽标本身
    都是单独一个 A，会被误判成「正确」项（实测踩过）。
    """
    hits = []
    for idx, line in enumerate(items):
        text = line.text.strip(" 。.、\t")
        if not text or len(text) > 4:
            continue
        if re.fullmatch(r"[A-Ha-h][\.、]?", text):     # 裸字母 = 徽标/图标，不是判断选项
            continue
        if not re.search(r"[\u4e00-\u9fa5√×✓✗]", text):
            continue
        fam = judge_family(text)
        if fam:
            hits.append((idx, fam, line))
    fams = [h[1] for h in hits]
    if len(set(fams)) < 2:
        return None
    first = hits[0][0]
    stem = _clean_stem("".join(l.text for l in items[:first]))
    if not stem:
        return None
    options = []
    for order, (_idx, _fam, ln) in enumerate(hits[:2]):
        options.append(Option("AB"[order], ln.text.strip(), ln.x, ln.y, ln.w, ln.h))
    return Quiz(stem=stem, options=options, qtype="judge", raw=[l.text for l in items])


def _parse_freeform(items: List[OcrLine], joined: str) -> Optional[Quiz]:
    """无字母、无判断词，但题干带问号且后面跟着几行等长短文本。

    这个分支最容易把「正常播放页」误判成题：课程页本来就有一句带问号的标题
    和几行正文。所以额外要求一条弹窗证据——题型标签（判断题/单选题…）或
    右上角的「关闭」。两个都没有，宁可不答，也不能乱点。
    """
    has_tag = any(word in joined for word in QUIZ_TAGS)
    if not has_tag and find_close_target(items) is None:
        return None
    q_idx = next((i for i, l in enumerate(items) if ("？" in l.text or "?" in l.text)), None)
    if q_idx is None:
        return None
    tail = items[q_idx + 1:]
    if not (2 <= len(tail) <= 6):
        return None
    if not all(2 <= len(t.text) <= 60 for t in tail):
        return None
    stem = _clean_stem("".join(l.text for l in items[:q_idx + 1]))
    if not stem:
        return None
    options = [Option(chr(65 + i), t.text, t.x, t.y, t.w, t.h) for i, t in enumerate(tail)]
    return Quiz(stem=stem, options=options, qtype=_qtype_of(joined), raw=[l.text for l in items])


QUIZ_TAGS = ("单选", "多选", "判断", "不定项", "选择题")
STEM_MAX_CHARS = 160          # 真题干再长也有限；整页正文拼出来的「题干」会远超
OPTION_Y_MIN = 0.06           # 选项纵向取值范围（相对帧高）
OPTION_Y_MAX = 0.86


def _plausible_quiz(quiz: Quiz, frame_h: Optional[int]) -> bool:
    """所有解析器共用的假题过滤器。宁可漏答一题，也不能在正常页面上乱点。

    三条硬指标，每条都有实测来源：
      ① 字母必须从 A 起连续（A,B,C…）。实测下载图标被 OCR 读成 G，
         于是在「缓存」那一行凑出一个从 G 开始的假题，点它正好点到「问答」。
      ② 题干不能太长。正常播放页的标题+正文拼起来 200+ 字，真弹窗题干很少过百。
      ③ 选项纵向位置必须在 6%~86% 之间。底栏在 0.88 以下，真弹窗选项在 0.42~0.55。
    """
    letters = [o.letter for o in quiz.options]
    if not (2 <= len(letters) <= 8):
        return False
    if letters != [chr(65 + i) for i in range(len(letters))]:
        return False
    if len(quiz.stem) > STEM_MAX_CHARS:
        return False
    if frame_h:
        for opt in quiz.options:
            ny = (opt.y + opt.h / 2.0) / float(frame_h)
            if not (OPTION_Y_MIN <= ny <= OPTION_Y_MAX):
                return False
    return True


def parse_quiz(lines: List[OcrLine], frame_h: Optional[int] = None) -> Optional[Quiz]:
    items = [l for l in lines if l.text and l.text.strip()]
    if not items:
        return None
    joined = "".join(l.text for l in items)
    if len(joined) < 8:
        return None

    for parser in (_parse_punct_options, _parse_badge_options, _parse_merged_options,
                   _parse_judge, _parse_freeform):
        try:
            quiz = parser(items, joined)
        except Exception:
            quiz = None
        if quiz and len(quiz.options) >= 2 and _plausible_quiz(quiz, frame_h):
            return quiz
    return None


def find_confirm_target(lines: List[OcrLine], exclude=()) -> Optional[Tuple[int, int]]:
    """定位确认/提交类按钮。弹窗按钮一般在最底部，取最靠下的那个。

    exclude 用来排除某些文案，例如「关闭」——答对收尾时不希望先把弹窗关掉。
    """
    exact: List[OcrLine] = []
    loose: List[OcrLine] = []
    skip = {w.replace(" ", "") for w in exclude}
    for line in lines:
        text = line.text.replace(" ", "")
        if text in skip:
            continue
        if text in CONFIRM_WORDS:
            exact.append(line)
        elif any(word in text for word in CONFIRM_WORDS) and len(text) <= 6 and text not in skip:
            loose.append(line)
    pool = exact or loose
    if not pool:
        return None
    target = max(pool, key=lambda l: l.cy)
    return target.center


def find_close_target(lines: List[OcrLine], frame_height: Optional[int] = None) -> Optional[Tuple[int, int]]:
    """找卡片右上角的「关闭」。只在上半屏找，避免误点页面里的关闭。"""
    limit = int(frame_height * 0.5) if frame_height else None
    cands = []
    for line in lines:
        text = line.text.replace(" ", "")
        if text in ("关闭", "×", "✕", "X关闭"):
            if limit is None or line.cy <= limit:
                cands.append(line)
    if not cands:
        return None
    target = min(cands, key=lambda l: (l.cy, -l.x))  # 最靠上、最靠右
    return target.center


def find_question_hint(lines: List[OcrLine]) -> bool:
    if not lines:
        return False
    joined = "".join(l.text for l in lines)
    if "？" in joined or "?" in joined:
        return True
    if any(("单选" in l.text or "多选" in l.text or "判断" in l.text or "不定项" in l.text) for l in lines):
        return True
    if sum(1 for l in lines if OPT_RE.match(l.text)) >= 2:
        return True
    if sum(1 for l in lines if BADGE_RE.match(l.text)) >= 2:
        return True
    return False


def dialog_state(lines: List[OcrLine]) -> str:
    """判断当前画面是什么。

    「有问号」远远不足以说明有弹窗——课程标题本身就常带问号，正文里也有。
    实测正是这条把正常播放页判成了弹题，于是脚本去「点选项」，结果点在底栏
    「问答」按钮上。现在必须同时有第二个证据：提交/关闭按钮，或至少两行
    选项样式的文字（`A、xxx` 或独立徽标）。
    """
    if not lines:
        return "none"
    has_confirm = find_confirm_target(lines) is not None
    has_close = find_close_target(lines) is not None
    opt_rows = sum(1 for l in lines if OPT_RE.match(l.text) or BADGE_RE.match(l.text))
    if find_question_hint(lines) and (has_confirm or has_close or opt_rows >= 2):
        return "quiz"
    if has_confirm:
        return "notice"
    return "unknown"

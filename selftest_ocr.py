# -*- coding: utf-8 -*-
"""OCR 端到端自检：合成一张「知到竖屏弹题」同排版图，跑真实 OCR + 解析。

不依赖任何真实截图，专门用来验证三件事：
    1. rapidocr 引擎在本机能正常加载、推理
    2. 徽标 + 独立文字 的排版能被 parse_quiz 正确切成选项
    3. 选项点击坐标落在行内、不压徽标圆圈

用法：
    python selftest_ocr.py            # 默认 900x1600 竖屏
    python selftest_ocr.py --save     # 额外把合成图存到 debug/mock_quiz.png
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402

import feedback as fbmod  # noqa: E402
from config import load_config  # noqa: E402
from logkit import setup_logging  # noqa: E402
from ocr_q import OcrEngine, dialog_state, parse_quiz  # noqa: E402

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhl.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]

# 与真实弹窗一致的四选项
STEM = "粟特人在华传播的宗教不包括："
OPTIONS = ["祆教", "佛教", "摩尼教", "景教"]
LETTERS = "ABCD"


def pick_font() -> str:
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    raise SystemExit("找不到中文字体，无法合成测试图（请检查 C:\\Windows\\Fonts）")


def draw_text(img, text, xy, size=34, color=(40, 40, 40), font_path=None):
    """用 PIL 画中文，再贴回 OpenCV 图。"""
    from PIL import Image, ImageDraw, ImageFont

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(font_path, size)
    draw.text(xy, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def make_mock(width=900, height=1600, mark=None, target=0, style="row") -> np.ndarray:
    """画一张弹窗：白色卡片 + 绿色题型标签 + 题干 + 圆形字母徽标四选项。

    mark:   None | "wrong" | "correct"
    target: 被标记的是第几个选项（0 起）
    style:  "row"   整行背景染色（很多在线答题界面是这种）
            "badge" 只染圆形徽标（知到实测更像这种）
    """
    font_path = pick_font()
    img = np.full((height, width, 3), 245, dtype=np.uint8)

    # 卡片
    card = (60, 300, width - 60, 1180)
    cv2.rectangle(img, (card[0], card[1]), (card[2], card[3]), (255, 255, 255), -1)
    cv2.rectangle(img, (card[0], card[1]), (card[2], card[3]), (225, 225, 225), 2)

    # 右上角关闭
    img = draw_text(img, "关闭", (card[2] - 120, card[1] + 26), 30, (130, 130, 130), font_path)
    # 绿色题型标签
    cv2.rectangle(img, (card[0] + 40, card[1] + 30), (card[0] + 190, card[1] + 88), (60, 190, 120), -1)
    img = draw_text(img, "单选题", (card[0] + 58, card[1] + 36), 32, (255, 255, 255), font_path)

    # 题干
    stem_y = card[1] + 130
    img = draw_text(img, "粟特人在华传播的宗教不包括：", (card[0] + 44, stem_y), 36, (30, 30, 30), font_path)

    start_y = stem_y + 130
    gap = 118

    # 先画整行背景（在文字下层）
    if mark and style == "row":
        cy = start_y + target * gap
        if mark == "wrong":
            cv2.rectangle(img, (card[0] + 36, cy - 52), (card[2] - 36, cy + 52), (208, 226, 250), -1)
        else:
            cv2.rectangle(img, (card[0] + 36, cy - 52), (card[2] - 36, cy + 52), (214, 242, 214), -1)

    for i, (letter, body) in enumerate(zip(LETTERS, OPTIONS)):
        cy = start_y + i * gap
        cx = card[0] + 96
        ring = (200, 200, 200)
        fill = (240, 240, 240)
        fg = (90, 90, 90)
        if mark and style == "badge" and i == target:
            if mark == "wrong":
                ring = fill = (70, 90, 235)   # 橙红，H≈7
                fg = (255, 255, 255)
            else:
                ring = fill = (90, 190, 70)   # 绿，H≈130
                fg = (255, 255, 255)
        cv2.circle(img, (cx, cy), 34, fill, -1)
        cv2.circle(img, (cx, cy), 34, ring, 2)
        img = draw_text(img, letter, (cx - 13, cy - 24), 34, fg, font_path)
        # 右侧文字，与徽标留出明显空隙（关键：两个独立文本框）
        img = draw_text(img, body, (cx + 70, cy - 26), 38, (40, 40, 40), font_path)

    # 底部翻页
    img = draw_text(img, "上一题", (card[0] + 60, card[3] - 90), 30, (150, 150, 150), font_path)
    img = draw_text(img, "1/1", (width // 2 - 20, card[3] - 90), 30, (150, 150, 150), font_path)
    img = draw_text(img, "下一题", (card[2] - 170, card[3] - 90), 30, (60, 150, 220), font_path)

    return img


def make_judge_mock(width=708, height=1224, wrong=True) -> np.ndarray:
    """复刻真机「判断题 · 答错」界面（2026-12 实测截图）。

    这张图验证三件事：
      · 判断题（对/错）能解析成 2 个选项
      · 选错的 B 是橙红徽标（H≈14），能被红族色相抓到
      · 右侧工具条里的「全屏/旋转/隐身/调字体 A 图标」被涂白屏蔽，
        不会污染解析结果
    """
    font = pick_font()
    img = np.full((height, width, 3), 40, dtype=np.uint8)

    # 标题栏 + 视频区
    cv2.rectangle(img, (0, 0), (width, 62), (245, 245, 247), -1)
    img = draw_text(img, "知到", (56, 16), 26, (40, 40, 40), font)
    cv2.rectangle(img, (0, 62), (width, 500), (58, 52, 46), -1)

    # 卡片
    cv2.rectangle(img, (28, 160), (547, 960), (255, 255, 255), -1)
    img = draw_text(img, "关闭", (500, 205), 26, (60, 60, 60), font)
    img = draw_text(img, "判断题", (56, 262), 28, (40, 180, 110), font)
    img = draw_text(img, "西方输入品多为奢侈品，主要有金银货币、金", (56, 330), 26, (40, 40, 40), font)
    img = draw_text(img, "银器、玻璃器、饰物等。", (56, 366), 26, (40, 40, 40), font)

    for i, (y, letter, body) in enumerate([(492, "A", "对"), (612, "B", "错")]):
        if i == 1:
            cv2.rectangle(img, (40, y - 24), (535, y + 62), (247, 247, 250), -1)
        fill, ring, fg = (255, 255, 255), (150, 150, 150), (110, 110, 110)
        if wrong and i == 1:
            fill = ring = (52, 86, 235)      # 橙红（BGR），H≈14
            fg = (255, 255, 255)
        cv2.circle(img, (74, y + 16), 17, fill, -1)
        cv2.circle(img, (74, y + 16), 17, ring, 1)
        img = draw_text(img, letter, (66, y), 26, fg, font)
        img = draw_text(img, body, (126, y), 30, (40, 40, 40), font)

    if wrong:
        cv2.rectangle(img, (222, 600), (356, 660), (108, 108, 108), -1)
        img = draw_text(img, "回答错误", (236, 610), 28, (255, 255, 255), font)
        img = draw_text(img, "正确答案：A", (56, 700), 28, (30, 30, 30), font)

    for x, label in [(164, "上一题"), (285, "1/1"), (376, "下一题")]:
        cv2.rectangle(img, (x - 16, 908), (x + 100, 960), (238, 238, 240), -1)
        img = draw_text(img, label, (x, 916), 24, (140, 140, 140), font)

    img = draw_text(img, "弹题是为了帮助同学们巩固知识点，不会影响到大家", (56, 980), 24, (90, 90, 90), font)

    # 右侧悬浮工具条：这些文案绝不能被当成按钮/选项
    cv2.rectangle(img, (640, 62), (width, height), (250, 250, 252), -1)
    for i, label in enumerate(["全屏", "旋转", "调字体", "音量", "吸边", "置顶", "隐身", "反馈", "全部"]):
        y = 100 + i * 108
        cv2.rectangle(img, (652, y - 12), (686, y + 20), (225, 225, 228), -1)
        if label == "调字体":
            img = draw_text(img, "A", (660, y - 10), 24, (90, 90, 90), font)
        img = draw_text(img, label, (648, y + 24), 22, (90, 90, 90), font)

    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="把合成图存到 debug/")
    args = ap.parse_args()

    cfg = load_config(None)
    log = setup_logging(cfg)

    frame = make_mock()
    if args.save:
        out = os.path.join(cfg["_paths"]["root"], "debug", "mock_quiz.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, frame)
        print(f"合成图已保存：{out}")

    print("=" * 62)
    print("OCR 端到端自检（合成图 → 真实 OCR → 解析 → 反馈判定）")
    print("=" * 62)

    ocr = OcrEngine(cfg, log)
    t0 = time.time()
    lines = ocr.read(frame)
    cost = time.time() - t0
    print(f"OCR 行数：{len(lines)}   单帧耗时：{cost * 1000:.0f} ms")
    if not lines:
        print("[FAIL] OCR 没有返回任何文本 —— 引擎或模型有问题")
        return 1
    for line in lines[:16]:
        print(f"  ({line.x:>4},{line.y:>4},{line.w:>4},{line.h:>3}) {line.text}")

    failures: list = []
    warns: list = []

    def check(name, ok, detail="", soft=False):
        tag = "PASS" if ok else ("WARN" if soft else "FAIL")
        print(f"[{tag}] {name}" + (f"  {detail}" if detail else ""))
        if not ok:
            (warns if soft else failures).append(name)

    quiz = parse_quiz(lines)
    check("解析出题目结构", quiz is not None)
    if quiz is None:
        print("\n未通过：解析失败")
        return 1

    check("题型=单选", quiz.qtype == "single", quiz.qtype)
    check("选项数=4", len(quiz.options) == 4, str(len(quiz.options)))
    check("字母序 ABCD", "".join(quiz.letters()) == "ABCD", "".join(quiz.letters()))
    # 生僻字（祆/袄）OCR 错读不影响本方案：只点击、不靠文字判断答案
    same = [o.text for o in quiz.options] == OPTIONS
    check("选项文本精确匹配", same, str([o.text for o in quiz.options]), soft=True)
    check("题干非空且含关键词", "粟特人" in quiz.stem and "不包括" in quiz.stem, quiz.stem)
    check("题干剥掉「关闭/单选题」", "关闭" not in quiz.stem and "单选题" not in quiz.stem, quiz.stem)
    check("对话框状态=quiz", dialog_state(lines) == "quiz", dialog_state(lines))

    # 点击坐标：必须落在行内、且在徽标右侧
    h, w = frame.shape[:2]
    for i, opt in enumerate(quiz.options):
        px, py = opt.center
        inside = 0 <= px < w and 0 <= py < h
        right_of_badge = px > 130
        check(
            f"选项{i + 1}({opt.letter}) 点击坐标合理",
            inside and right_of_badge,
            f"({px},{py}) 行框=({opt.x},{opt.y},{opt.w},{opt.h})",
        )

    # ---------------- 反馈颜色判定 ---------------- #
    print("-" * 62)
    print("反馈颜色判定（四组真实状态）")
    fcfg = cfg["answer"]["feedback"]

    def fb_case(label, mark, target, style, expect_status, expect_idx):
        img = make_mock(mark=mark, target=target, style=style)
        q = parse_quiz(ocr.read(img))
        if q is None:
            check(f"{label} 解析", False, "解析失败")
            return
        states, gb, rb = fbmod.analyze_options(img, q.options, fcfg)
        res = fbmod.judge(states, fcfg)
        ok = res.status == expect_status and res.correct_index == expect_idx
        check(
            label,
            ok,
            f"→ {res.status}(idx={res.correct_index}) 期望 {expect_status}(idx={expect_idx}) | {res.note}",
        )
        if args.save and not ok:
            out = os.path.join(cfg["_paths"]["root"], "debug", f"mock_fb_{style}_{mark}.png")
            cv2.imwrite(out, fbmod.debug_image(img, q.options, states, gb, rb))

    # 只染徽标圆（知到实测形态）
    fb_case("徽标橙红 → 判错", "wrong", 1, "badge", "wrong", None)
    fb_case("徽标转绿 → 判对(C)", "correct", 2, "badge", "correct", 2)
    # 整行背景染色（其他在线答题界面常见）
    fb_case("整行浅红 → 判错", "wrong", 2, "row", "wrong", None)
    fb_case("整行浅绿 → 判对(A)", "correct", 0, "row", "correct", 0)
    # 无标记时绝不能误判
    fb_case("无标记 → unknown", None, 0, "badge", "unknown", None)

    # ---------------- 真机判断题布局 ---------------- #
    print("-" * 62)
    print("真机判断题 · 答错态（含右侧工具条，验证涂白屏蔽）")
    jf = make_judge_mock()
    if args.save:
        cv2.imwrite(os.path.join(cfg["_paths"]["root"], "debug", "mock_judge.png"), jf)
    jlines = ocr.read(jf)
    jtext = "".join(l.text for l in jlines)
    jq = parse_quiz(jlines)
    if jq is None:
        # 真机小字号会整行漏检，靠 read_quiz 的放大重试兜底
        jlines, jq = ocr.read_quiz(jf)
        jtext = "".join(l.text for l in jlines)
        check("放大重试后解析成功", jq is not None, "1.5x 兜底路径")

    check("判断题解析成功", jq is not None)
    if jq is not None:
        check("题型=judge", jq.qtype == "judge", jq.qtype)
        check("两个选项", len(jq.options) == 2, str(len(jq.options)))
        check("选项是对/错", [o.text for o in jq.options] == ["对", "错"],
              str([o.text for o in jq.options]))
        check("题干是那句陈述", "西方输入品" in jq.stem, jq.stem)

        jstates, jgb, jrb = fbmod.analyze_options(jf, jq.options, fcfg)
        check("选错的 B 被判为红", fbmod.red_score(jstates[1], fcfg) > 0,
              str([str(s) for s in jstates]))
        check("A 没有被误判成绿", fbmod.green_score(jstates[0], fcfg) == 0,
              str(jstates[0]))

    check("工具条文案未进入 OCR", not any(w in jtext for w in ("隐身", "置顶", "吸边", "调字体")),
          jtext[:60])
    st, lt = fbmod.parse_text_signals(jtext)
    check("文案判出「回答错误」", st == "wrong", st or "-")
    check("文案给出「正确答案：A」", lt == "A", lt or "-")


    print("-" * 62)
    if warns:
        print(f"软告警 {len(warns)} 项（不影响运行）：{warns}")
    if failures:
        print(f"失败 {len(failures)} 项：{failures}")
        return 1
    print("全部通过 ✅  OCR 解析 + 反馈判定链路可用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

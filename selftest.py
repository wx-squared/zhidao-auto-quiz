# -*- coding: utf-8 -*-
"""离线自检：不截图、不点击、不需要 OCR 引擎，纯验证解析与决策逻辑。

    python selftest.py

全部通过说明「题目结构化」这块是好的，
真正跑之前再配合 --dry-run 做一次真机空跑即可。
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config  # noqa: E402
from ocr_q import OcrLine, dialog_state, find_close_target, parse_quiz  # noqa: E402

FAILS = []


def check(name: str, cond: bool, extra: str = "") -> None:
    if cond:
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        FAILS.append(name)


def lines(*texts: str):
    """伪造 OCR 结果：每行 28px 高，顺次往下排。"""
    out = []
    for i, text in enumerate(texts):
        out.append(OcrLine(text=text, x=120, y=200 + i * 28, w=max(40, len(text) * 14), h=22, conf=0.95))
    return out


def rows(*specs):
    """按真实排版伪造 OCR：specs = (y, [(x, text), ...])。"""
    out = []
    for y, cells in specs:
        for x, text in cells:
            out.append(OcrLine(text=text, x=x, y=y, w=max(18, len(text) * 13), h=20, conf=0.95))
    out.sort(key=lambda l: (l.y // 16, l.x))
    return out


def t_badge_layout():
    """复刻真实弹窗：圆形字母徽标 + 独立文字，无标点。"""
    print("\n[0] 真机排版（徽标 + 独立文字）")
    shot = rows(
        (196, [(500, "关闭")]),
        (211, [(60, "单选题")]),
        (262, [(60, "粟特人在华传播的宗教不包括：")]),
        (390, [(78, "A"), (135, "祆教")]),
        (462, [(78, "B"), (135, "佛教")]),
        (534, [(78, "C"), (135, "摩尼教")]),
        (606, [(78, "D"), (135, "景教")]),
        (760, [(60, "弹题是为了帮助同学们巩固知识点")]),
        (790, [(80, "上一题"), (300, "下一题")]),
    )
    quiz = parse_quiz(shot)
    check("识别为题目", quiz is not None)
    if not quiz:
        return
    check("题型=single", quiz.qtype == "single", quiz.qtype)
    check("选项数=4", len(quiz.options) == 4, str(len(quiz.options)))
    check("字母 A-D", quiz.letters() == ["A", "B", "C", "D"], str(quiz.letters()))
    check("选项文字正确", [o.text for o in quiz.options] == ["祆教", "佛教", "摩尼教", "景教"],
          str([o.text for o in quiz.options]))
    check("题干剥掉「关闭/单选题」", quiz.stem.startswith("粟特人在华传播的宗教不包括"), repr(quiz.stem))
    check("题干不含「关闭」", "关闭" not in quiz.stem, repr(quiz.stem))
    if quiz.options:
        a = quiz.options[0]
        # 选项框取的是「文字行」，不再包住徽标圆圈：
        # 点文字区比点徽标更稳（多选时徽标是复选框，点它也一样切换）
        check("选项框取文字行（在徽标右侧）", a.x >= 100 and a.w > 10, f"x={a.x} w={a.w}")
        cx = a.center[0]
        check("点击点落在行内", a.x < cx < a.x + a.w, f"cx={cx}")
        check("点击点避开徽标圆心", cx > a.x - 20, f"cx={cx}")

    close_at = find_close_target(shot, frame_height=1093)
    check("能定位右上角「关闭」", close_at is not None, str(close_at))


def t_merged():
    """OCR 把徽标和文字黏成一个框时的降级路径。"""
    print("\n[0b] 黏连排版（A 祆教）")
    shot = rows(
        (211, [(60, "单选题")]),
        (262, [(60, "粟特人在华传播的宗教不包括：")]),
        (390, [(78, "A 祆教")]),
        (462, [(78, "B 佛教")]),
        (534, [(78, "C 摩尼教")]),
        (606, [(78, "D 景教")]),
    )
    quiz = parse_quiz(shot)
    check("识别为题目", quiz is not None)
    if quiz:
        check("选项数=4", len(quiz.options) == 4, str(len(quiz.options)))
        check("首项=祆教", quiz.options[0].text == "祆教", quiz.options[0].text)


def t_single():
    print("\n[1] 单选题解析")
    quiz = parse_quiz(lines(
        "第1题 单选题",
        "下列关于马克思主义基本原理的说法，正确的是（  ）",
        "A、物质决定意识",
        "B、意识决定物质",
        "C、二者互不相干",
        "D、以上都不对",
    ))
    check("识别为题目", quiz is not None)
    if not quiz:
        return
    check("题型=single", quiz.qtype == "single", quiz.qtype)
    check("选项数=4", len(quiz.options) == 4, str(len(quiz.options)))
    check("字母 A-D", quiz.letters() == ["A", "B", "C", "D"], str(quiz.letters()))
    check("题干去掉「第1题 单选题」", "第1题" not in quiz.stem and "单选题" not in quiz.stem, quiz.stem)
    check("题干含问号", "？" in quiz.stem or "（" in quiz.stem, quiz.stem)


def t_multi():
    print("\n[2] 多选题解析")
    quiz = parse_quiz(lines(
        "第3题 多选题",
        "下列属于四个自信的有（  ）",
        "A、道路自信",
        "B、理论自信",
        "C、制度自信",
        "D、文化自信",
    ))
    check("识别为题目", quiz is not None)
    if quiz:
        check("题型=multi", quiz.qtype == "multi", quiz.qtype)


def t_judge():
    print("\n[3] 判断题解析")
    quiz = parse_quiz(lines(
        "判断题",
        "实践是检验真理的唯一标准。",
        "正确",
        "错误",
    ))
    check("识别为题目", quiz is not None)
    if not quiz:
        return
    check("题型=judge", quiz.qtype == "judge", quiz.qtype)
    check("选项数=2", len(quiz.options) == 2, str(len(quiz.options)))
    check("题干不含「判断题」", "判断题" not in quiz.stem, quiz.stem)


def t_notice():
    print("\n[4] 非题目提示框")
    ls = lines("提示", "本小节学习已完成，是否继续下一小节？", "取消", "确定")
    check("判定为 quiz（含问号）", dialog_state(ls) == "quiz", dialog_state(ls))
    ls2 = lines("系统提示", "网络连接已断开", "我知道了")
    check("判定为 notice", dialog_state(ls2) == "notice", dialog_state(ls2))


def main() -> int:
    print("=" * 60)
    print("知到脚本离线自检")
    print("=" * 60)
    t_badge_layout()
    t_merged()
    t_single()
    t_multi()
    t_judge()
    t_notice()
    print("\n" + "=" * 60)
    if FAILS:
        print(f"失败 {len(FAILS)} 项：{FAILS}")
        return 1
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())

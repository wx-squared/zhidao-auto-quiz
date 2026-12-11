"""点击体检工具：一条命令告诉你「为什么脚本点不动」。

    python probe_click.py            # 体检:权限 / DPI / 窗口 / 遮挡 / 截图一致性
    python probe_click.py --quiz     # 顺便识别当前弹题，列出每个选项的屏幕坐标与命中情况
    python probe_click.py --quiz --hit A
                                     # 真点一下 A 选项，报告三种注入方式哪种生效

判断依据全部来自现场环境，不猜：
  * 目标进程是管理员而本进程不是 → UIPI 会静默丢弃模拟点击（最常见原因）
  * 点击点最上层窗口不是目标窗口 → 被广告/别的窗口挡住
  * SetCursorPos 后光标没到位 → 输入被系统或安全软件拦下
  * 注入后整行像素没变化 → 容器丢弃了合成输入
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from ctypes import wintypes

sys.path.insert(0, ".")

import numpy as np  # noqa: E402

import cv2  # noqa: E402

from capture import (  # noqa: E402
    Win32Backend,
    enable_dpi_awareness,
    is_elevated,
    process_elevated,
)
from config import load_config  # noqa: E402
from logkit import setup_logging  # noqa: E402
from ocr_q import OcrEngine, parse_quiz  # noqa: E402

user32 = ctypes.windll.user32


def cursor_pos():
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def zh(flag):
    return {True: "管理员", False: "普通用户", None: "未知"}[flag if flag in (True, False, None) else None]


class _Tee:
    """控制台 + 报告文件双写，体检结果不会随窗口关闭而丢失。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass

    def isatty(self):
        return False


def band(frame, y, pad=42):
    h = frame.shape[0]
    return frame[max(0, y - pad):min(h, y + pad), :].copy()


def _open_report(cfg):
    """把体检输出同时写进 logs/probe_report.txt（关掉窗口也留证据）。"""
    try:
        path = os.path.join(cfg["_paths"]["logs"], "probe_report.txt")
        fh = open(path, "w", encoding="utf-8")
        out = sys.__stdout__ or sys.stdout
        err = sys.__stderr__ or sys.stderr
        sys.stdout = _Tee(out, fh)
        sys.stderr = _Tee(err, fh)
        print(f"[报告文件] {path}")
        return fh
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiz", action="store_true", help="识别当前弹题并列出选项坐标")
    ap.add_argument("--hit", metavar="LETTER", help="真点一下该字母选项，测三种注入方式")
    ap.add_argument("--click", nargs=2, type=int, metavar=("X", "Y"), help="点客户区任意坐标")
    ap.add_argument("--settle", type=float, default=0.5)
    args = ap.parse_args()

    enable_dpi_awareness()
    cfg = load_config("config.yaml")
    log = setup_logging(cfg)
    _open_report(cfg)

    print("=" * 66)
    print("① 权限（决定合成点击会不会被系统丢弃）")
    print("=" * 66)
    backend = Win32Backend(cfg, log)
    if not backend.attach():
        print("[FAIL] 没锁定到窗口：确认知到已打开且没有最小化")
        return 1
    pid = backend.target_pid()
    mine, theirs = is_elevated(), process_elevated(pid)
    print(f"  本进程      : {zh(mine)}")
    print(f"  知到进程    : {zh(theirs)}  (pid={pid})")
    if mine is False and theirs is True:
        print("  ❌ 结论：目标进程是管理员、脚本不是 → UIPI 会丢弃所有模拟点击")
        print("     解决：以管理员身份运行脚本（config.yaml 里 auto_elevate=true 时会自动弹 UAC）")
    elif mine is True:
        print("  ✅ 权限对等，模拟点击不会被 UIPI 拦")
    else:
        print("  ⚠ 无法确认，若点击无效优先试管理员运行")

    print()
    print("=" * 66)
    print("② 显示与坐标")
    print("=" * 66)
    try:
        val = wintypes.DWORD(0)
        ctypes.windll.shcore.GetProcessDpiAwareness(None, ctypes.byref(val))
        print(f"  DPI 感知    : {val.value}（2=per-monitor，坐标不会被缩放）")
    except Exception:
        pass
    hdc = user32.GetDC(0)
    dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)
    user32.ReleaseDC(0, hdc)
    print(f"  系统缩放    : {dpi}/96 = {dpi / 96 * 100:.0f}%")

    rect = backend.region()
    frame = backend.grab()
    if frame is None:
        print("[FAIL] 截图为空")
        return 1
    fh, fw = frame.shape[:2]
    print(f"  客户区      : {rect.width}x{rect.height} @ ({rect.left},{rect.top})")
    print(f"  截图        : {fw}x{fh}")
    if abs(fw - rect.width) > 2 or abs(fh - rect.height) > 2:
        print("  ❌ 截图与客户区不一致 → 点击坐标会整体偏移")
    else:
        print("  ✅ 截图与客户区一致，坐标无需换算")

    print()
    print("=" * 66)
    print("③ 遮挡检查")
    print("=" * 66)
    for name, (cx, cy) in {
        "窗口中心": (rect.width // 2, rect.height // 2),
        "视频区": (rect.width // 2, int(rect.height * 0.2)),
    }.items():
        sx, sy = rect.left + cx, rect.top + cy
        ok = backend.hit_ok(sx, sy)
        mark = "✅" if ok else "❌ 被遮挡"
        print(f"  {name:<6}: {mark}  {backend.hit_report(sx, sy)}")
    fg = user32.GetForegroundWindow()
    buf = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(fg, buf, 256)
    print(f"  当前前台    : {buf.value!r}" + ("  ← 不是知到" if fg != backend.hwnd else ""))

    # ---------------- 选项 ---------------- #
    quiz = parse_quiz(OcrEngine(cfg, log).read(frame)) if (args.quiz or args.hit) else None
    targets = {}
    if args.quiz or args.hit:
        print()
        print("=" * 66)
        print("④ 当前弹题解析")
        print("=" * 66)
        if quiz is None:
            print("  当前画面没有识别到弹题（等它弹出来再跑）")
            if args.hit:
                return 1
        else:
            print(f"  题型: {quiz.qtype}")
            print(f"  题干: {quiz.stem[:70]}")
            for opt in quiz.options:
                cx, cy = opt.center
                sx, sy = rect.left + cx, rect.top + cy
                targets[opt.letter] = (cx, cy)
                hit = backend.hit_ok(sx, sy)
                print(f"   {opt.letter}. {opt.text[:26]:<28} 客户区({cx:>3},{cy:>4})"
                      f" 屏幕({sx},{sy}) {'✅' if hit else '❌遮挡'}")

    # ---------------- 真点 ---------------- #
    point = None
    label = ""
    if args.hit:
        if args.hit.upper() not in targets:
            print(f"  没有 {args.hit} 这个选项")
            return 1
        point, label = targets[args.hit.upper()], f"选项{args.hit.upper()}"
    elif args.click:
        point, label = tuple(args.click), f"({args.click[0]},{args.click[1]})"

    if point is None:
        print("\n（未点击。加 --quiz --hit A 可实测点击是否生效）")
        return 0

    x, y = int(point[0]), int(point[1])
    sx, sy = rect.left + x, rect.top + y
    print()
    print("=" * 66)
    print(f"⑤ 实测点击 {label} → 客户区({x},{y}) 屏幕({sx},{sy})")
    print("=" * 66)

    before = cursor_pos()
    user32.SetCursorPos(sx, sy)
    time.sleep(0.05)
    after = cursor_pos()
    moved = after == (sx, sy)
    print(f"  SetCursorPos : {before} → {after}  {'✅ 光标到位' if moved else '❌ 光标没动（输入被拒）'}")
    if not moved:
        print("  说明输入层就已经被拦了，先解决权限问题再看别的")

    base = band(frame, y)
    cur = frame
    for name, fn in (
        ("global", backend.click_global),
        ("message", backend.click_message),
        ("focus_global", lambda a, b: (backend.force_front(), backend.click_global(a, b))[1]),
    ):
        t0 = time.time()
        ok = fn(x, y)
        time.sleep(args.settle)
        cur = backend.grab()
        if cur is None or cur.shape[:2] != frame.shape[:2]:
            print(f"  {name:<13}: 截图异常，跳过")
            continue
        diff = int(np.count_nonzero(cv2.absdiff(base, band(cur, y)).max(axis=2) > 18))
        verdict = "✅ 界面有变化，这种方式可用" if diff >= 30 else "❌ 界面无变化，被丢弃"
        print(f"  {name:<13}: 返回={ok}  变化像素={diff:<6} {verdict}  ({(time.time() - t0) * 1000:.0f}ms)")
        if diff >= 30:
            print(f"\n  结论：用 {name} 就能点动。脚本会自动优先用这种方式。")
            cv2.imwrite("debug/probe_after.png", cur)
            return 0

    cv2.imwrite("debug/probe_after.png", cur)
    print("\n  ❌ 三种方式都没能让界面响应")
    print("     1) 先确认是以管理员身份运行（最常见）")
    print("     2) 确认知到窗口在最前、没被广告浮窗挡住")
    print("     3) 把 debug/probe_after.png 发出来，对照看点击是否落在选项上")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

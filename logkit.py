# -*- coding: utf-8 -*-
"""日志：运行日志 watcher.log（滚动）+ 作答流水 answers.log + 控制台。

两个关键设计（都是被真机事故逼出来的）：

1. **关掉控制台 QuickEdit**。Windows 控制台默认开了「快速编辑模式」：只要有人在
   控制台窗口里点一下、拖选了几个字，所有写 stdout 的进程就会被挂起，直到按 Esc
   或再次点击。表现就是「脚本跑了十几分钟，忽然弹题不响应了，点一下屏幕又活了」——
   日志里会看到两条相邻语句之间隔了几十秒甚至几分钟。

2. **日志走队列，主循环永不因 I/O 阻塞**。即使控制台又被人点中、或者杀毒软件正在
   扫日志文件，主线程也只是把记录丢进队列，立刻返回。队列满了就丢最旧的，绝不阻塞。
"""
from __future__ import annotations

import atexit
import ctypes
import logging
import logging.handlers
import os
import queue
import sys
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, Optional

# Windows 控制台模式位
_ENABLE_EXTENDED_FLAGS = 0x0080
_ENABLE_QUICK_EDIT_MODE = 0x0040
_ENABLE_INSERT_MODE = 0x0020
_STD_INPUT, _STD_OUTPUT, _STD_ERROR = -10, -11, -12


def _fix_console() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass


def disable_console_quick_edit() -> bool:
    """关闭控制台快速编辑/插入模式，避免「点一下就卡死」。"""
    if sys.platform != "win32":
        return False
    try:
        k32 = ctypes.windll.kernel32
        k32.GetStdHandle.argtypes = [ctypes.c_int]
        k32.GetStdHandle.restype = ctypes.c_void_p
        k32.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.GetConsoleMode.restype = ctypes.c_int
        k32.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetConsoleMode.restype = ctypes.c_int

        ok = False
        for std in (_STD_INPUT, _STD_OUTPUT, _STD_ERROR):
            handle = k32.GetStdHandle(std)
            if not handle or handle == ctypes.c_void_p(-1).value:
                continue
            mode = ctypes.c_uint32(0)
            if not k32.GetConsoleMode(ctypes.c_void_p(handle), ctypes.byref(mode)):
                continue
            new_mode = (mode.value | _ENABLE_EXTENDED_FLAGS) & ~_ENABLE_QUICK_EDIT_MODE & ~_ENABLE_INSERT_MODE
            if new_mode != mode.value and k32.SetConsoleMode(ctypes.c_void_p(handle), new_mode):
                ok = True
        return ok
    except Exception:
        return False


class _DropQueue(queue.Queue):
    """有界队列，满了丢最旧的一条，绝不阻塞生产者。"""

    def put_nowait(self, item):  # type: ignore[override]
        try:
            super().put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            self.get_nowait()          # 丢最旧的
        except queue.Empty:
            pass
        try:
            super().put_nowait(item)
        except queue.Full:
            pass


_listener: Optional[logging.handlers.QueueListener] = None
_queue: Optional[_DropQueue] = None
_dropped = 0


def _shutdown_logging() -> None:
    global _listener
    if _listener is not None:
        try:
            _listener.stop()
        except Exception:
            pass
        _listener = None


def setup_logging(cfg: Dict[str, Any]) -> logging.Logger:
    global _listener, _queue

    _fix_console()
    quick_edit_off = disable_console_quick_edit()

    log_dir = cfg["_paths"]["logs"]
    os.makedirs(log_dir, exist_ok=True)

    plain = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-12s | %(message)s", "%H:%M:%S"
    )

    root = logging.getLogger("zhidao")
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.propagate = False

    file_handler = RotatingFileHandler(
        os.path.join(log_dir, "watcher.log"),
        maxBytes=8 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(plain)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(plain)

    # 所有写盘/写控制台的动作都搬到后台线程
    if _listener is not None:
        _shutdown_logging()
    _queue = _DropQueue(maxsize=8000)
    root.addHandler(logging.handlers.QueueHandler(_queue))
    _listener = logging.handlers.QueueListener(
        _queue, file_handler, console, respect_handler_level=True
    )
    _listener.start()
    atexit.register(_shutdown_logging)

    if not quick_edit_off:
        root.debug("未能关闭控制台快速编辑模式（非 Windows 或已是最简模式）")

    # 作答流水：只记题目 / 答案 / 来源，方便复盘
    event = logging.getLogger("zhidao.event")
    event.setLevel(logging.INFO)
    for handler in list(event.handlers):
        event.removeHandler(handler)
    event.propagate = False
    event_file = RotatingFileHandler(
        os.path.join(log_dir, "answers.log"),
        maxBytes=8 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    event_file.setLevel(logging.INFO)
    event_file.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    event.addHandler(event_file)

    return root

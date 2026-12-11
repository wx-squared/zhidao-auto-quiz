# -*- coding: utf-8 -*-
"""截图 / 点击后端。

两个实现：
  * Win32Backend —— 抓窗口客户区 + SetCursorPos/mouse_event 点击（默认，通用）
  * AdbBackend   —— 应用宝 PC 版若暴露了 adb 端口，直接 screencap + input tap（无 DPI 问题，最稳）

auto 模式先探测 adb，失败自动回退 win32。
"""
from __future__ import annotations

import ctypes
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


class _POINT(ctypes.Structure):  # noqa: N801
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


@dataclass
class Rect:
    left: int
    top: int
    width: int
    height: int

    def as_mss(self) -> Dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    @property
    def center(self):
        return self.left + self.width // 2, self.top + self.height // 2


def enable_dpi_awareness() -> None:
    """必须在任何 win32 调用之前执行，否则高 DPI 下坐标会有缩放偏差。"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE_V2
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# 完整性级别（UIPI）
# --------------------------------------------------------------------------- #
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION_ID = 20
_PROCESS_QUERY_LIMITED = 0x1000


class _TOKEN_ELEVATION(ctypes.Structure):
    _fields_ = [("TokenIsElevated", ctypes.c_ulong)]


def _token_elevated(token) -> Optional[bool]:
    """查询给定 token 是否提权。"""
    try:
        from ctypes import wintypes

        adv = ctypes.windll.advapi32
        adv.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        adv.GetTokenInformation.restype = wintypes.BOOL
        te = _TOKEN_ELEVATION()
        size = wintypes.DWORD()
        ok = adv.GetTokenInformation(
            token, _TOKEN_ELEVATION_ID, ctypes.byref(te),
            ctypes.sizeof(te), ctypes.byref(size),
        )
        return bool(te.TokenIsElevated) if ok else None
    except Exception:
        return None


def _open_token(handle) -> Optional[int]:
    try:
        from ctypes import wintypes

        adv = ctypes.windll.advapi32
        adv.OpenProcessToken.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.HANDLE),
        ]
        adv.OpenProcessToken.restype = wintypes.BOOL
        tok = wintypes.HANDLE()
        if not adv.OpenProcessToken(handle, _TOKEN_QUERY, ctypes.byref(tok)):
            return None
        return tok
    except Exception:
        return None


def is_elevated() -> Optional[bool]:
    """当前进程是否以管理员身份运行。"""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        tok = _open_token(k32.GetCurrentProcess())
        if tok is None:
            return None
        result = _token_elevated(tok)
        k32.CloseHandle(tok)
        return result
    except Exception:
        return None


def process_elevated(pid: int) -> Optional[bool]:
    """目标进程是否以管理员身份运行。"""
    if sys.platform != "win32" or not pid:
        return None
    try:
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(_PROCESS_QUERY_LIMITED, False, int(pid))
        if not h:
            return None
        tok = _open_token(h)
        result = _token_elevated(tok) if tok else None
        if tok:
            k32.CloseHandle(tok)
        k32.CloseHandle(h)
        return result
    except Exception:
        return None


def relaunch_elevated(argv, cwd: str) -> bool:
    """以管理员身份重启自己（弹 UAC）。成功返回 True。"""
    if sys.platform != "win32":
        return False
    try:
        params = " ".join(f'"{a}"' if " " in a else a for a in argv)
        exe = sys.executable
        # pythonw 无法显示控制台，强制用 python.exe
        if exe.lower().endswith("pythonw.exe"):
            exe = exe[:-len("pythonw.exe")] + "python.exe"
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, cwd, 1)
        return int(rc) > 32
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Win32
# --------------------------------------------------------------------------- #
class Win32Backend:
    name = "win32"

    def __init__(self, cfg: Dict[str, Any], log) -> None:
        self.cfg = cfg
        self.log = log
        self.hwnd: Optional[int] = None
        self._mss = None
        self._pw_ok: Optional[bool] = None   # PrintWindow 是否可用（None = 还没试过）
        self._front_pull_at = 0.0

    # ---------------- 窗口 ---------------- #
    def attach(self) -> bool:
        try:
            import win32gui
        except ImportError:
            self.log.error("缺少 pywin32：pip install pywin32")
            return False

        kws = [str(k).lower() for k in self.cfg["window"]["title_keywords"] if k]
        min_w = int(self.cfg["window"]["min_width"])
        min_h = int(self.cfg["window"]["min_height"])
        cands = []

        def _cb(hwnd, _extra):
            try:
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                title = win32gui.GetWindowText(hwnd) or ""
                if not title:
                    return True
                low = title.lower()
                if kws and not any(k in low for k in kws):
                    return True
                l, t, r, b = win32gui.GetClientRect(hwnd)
                w, h = r - l, b - t
                if w < min_w or h < min_h:
                    return True
                cands.append((w * h, hwnd, title, w, h))
            except Exception:
                pass
            return True

        win32gui.EnumWindows(_cb, None)
        if not cands:
            self.hwnd = None
            return False

        cands.sort(key=lambda x: x[0], reverse=True)
        area, hwnd, title, w, h = cands[0]
        self.hwnd = hwnd
        self.log.info("窗口已锁定：%r  hwnd=%s  客户区=%dx%d", title, hwnd, w, h)
        return True

    def region(self) -> Optional[Rect]:
        try:
            import win32gui
        except ImportError:
            return None
        if not self.hwnd or not win32gui.IsWindow(self.hwnd):
            if not self.attach():
                return None
        try:
            l, t, r, b = win32gui.GetClientRect(self.hwnd)
            p1 = win32gui.ClientToScreen(self.hwnd, (l, t))
            p2 = win32gui.ClientToScreen(self.hwnd, (r, b))
        except Exception:
            self.hwnd = None
            return None
        w, h = p2[0] - p1[0], p2[1] - p1[1]
        if w <= 0 or h <= 0:
            self.hwnd = None
            return None
        return Rect(p1[0], p1[1], w, h)

    def focus(self) -> bool:
        if not self.hwnd:
            return False
        try:
            import win32con
            import win32gui
            import win32process
        except ImportError:
            return False

        if win32gui.IsIconic(self.hwnd):
            win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
            time.sleep(0.4)
        if win32gui.GetForegroundWindow() == self.hwnd:
            return True
        try:
            win32gui.SetForegroundWindow(self.hwnd)
        except Exception:
            # 前台锁：临时 AttachThreadInput 抢焦点
            try:
                fg = win32gui.GetForegroundWindow()
                t1 = win32process.GetWindowThreadProcessId(fg)[0]
                t2 = win32process.GetWindowThreadProcessId(self.hwnd)[0]
                if t1 != t2:
                    win32process.AttachThreadInput(t1, t2, True)
                win32gui.BringWindowToTop(self.hwnd)
                win32gui.SetForegroundWindow(self.hwnd)
                if t1 != t2:
                    win32process.AttachThreadInput(t1, t2, False)
            except Exception as exc:
                self.log.debug("窗口置前失败：%s", exc)
        time.sleep(0.15)
        return win32gui.GetForegroundWindow() == self.hwnd

    # ---------------- 抓图 / 点击 ---------------- #
    def grab(self) -> Optional[np.ndarray]:
        """抓客户区画面。

        mss 抓的是「屏幕上那块矩形」——知到一旦被别的窗口盖住（控制台、任务管理器、
        广告浮窗），抓到的就是别人的画面，OCR 会把别人的字当题目，然后在错误的位置
        瞎点。这是「弹题明明在，脚本却没反应」的另一大来源。

        所以先做命中测试：被遮挡时改用 PrintWindow(PW_RENDERFULLCONTENT) 直接向
        窗口要一帧，完全不看屏幕。识别照常，点击前再把它拉回最前即可。
        """
        rect = self.region()
        if rect is None:
            return None
        if not self._is_front():
            # 被遮挡时屏幕上抓到的不是知到：先试 PrintWindow（不是所有窗口都给），
            # 拿不到就把窗口拉回最前再抓，绝不拿别人的画面去识别/点击。
            if self._pw_ok is not False:
                img = self._grab_printwindow()
                if img is not None:
                    self._pw_ok = True
                    return img
                self._pw_ok = False
            self._ensure_front_soon()
        try:
            if self._mss is None:
                import mss
                self._mss = mss.mss()
            shot = self._mss.grab(rect.as_mss())
            arr = np.frombuffer(shot.rgb, dtype=np.uint8).reshape(shot.height, shot.width, 3)
            return arr[:, :, ::-1].copy()  # RGB -> BGR，统一给 cv2 用
        except Exception as exc:
            self.log.debug("mss 抓图失败：%s，改用 PrintWindow", exc)
            return self._grab_printwindow()

    def _is_front(self) -> bool:
        """客户区中心点最上层的窗口是不是自己。"""
        rect = self.region()
        if rect is None:
            return True
        try:
            return self.owns(self.window_at(rect.left + rect.width // 2, rect.top + rect.height // 2))
        except Exception:
            return True

    def _ensure_front_soon(self) -> None:
        """被遮挡就拉回最前，恢复屏幕抓图的正确性（限频，避免每帧都抢焦点）。"""
        now = time.time()
        if now - getattr(self, "_front_pull_at", 0.0) < 2.0:
            return
        self._front_pull_at = now
        self.log.debug("窗口被遮挡，拉回最前")
        try:
            self.force_front()
        except Exception:
            pass
        time.sleep(0.2)

    def _grab_printwindow(self) -> Optional[np.ndarray]:
        """向窗口要一帧，窗口被遮挡/未激活也能拿到内容（Qt/Chromium 需要 flag=2）。"""
        try:
            import win32gui
            import win32ui

            hwnd = self.hwnd
            if not hwnd:
                return None
            wl, wt, wr, wb = win32gui.GetWindowRect(hwnd)
            w, h = wr - wl, wb - wt
            cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
            cw, ch = cr - cl, cb - ct
            if w <= 0 or h <= 0 or cw <= 0 or ch <= 0:
                return None

            hwnd_dc = win32gui.GetWindowDC(hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bmp)
            try:
                ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 2)
                if not ok:
                    return None
                info = bmp.GetInfo()
                bits = bmp.GetBitmapBits(True)
                arr = np.frombuffer(bits, dtype=np.uint8).reshape(info["bmHeight"], info["bmWidth"], 4)
                img = arr[:, :, :3].copy()
            finally:
                win32gui.DeleteObject(bmp.GetHandle())
                save_dc.DeleteDC()
                mfc_dc.DeleteDC()
                win32gui.ReleaseDC(hwnd, hwnd_dc)

            # 只留客户区：PrintWindow 画的是整窗，按客户区在窗口中的偏移裁掉标题栏/边框
            ox = win32gui.ClientToScreen(hwnd, (0, 0))[0] - wl
            oy = win32gui.ClientToScreen(hwnd, (0, 0))[1] - wt
            img = img[oy:oy + ch, ox:ox + cw]
            if img.size == 0 or float(img.mean()) < 3.0:   # 全黑 = 这个窗口不给 PrintWindow
                return None
            return img.copy()
        except Exception as exc:
            self.log.debug("PrintWindow 抓图失败：%s", exc)
            return None

    # ---------------- 命中测试 ---------------- #
    def owns(self, hwnd: int) -> bool:
        """hwnd 是不是目标窗口本身或它的子孙。"""
        if not self.hwnd or not hwnd:
            return False
        try:
            import win32gui

            if hwnd == self.hwnd:
                return True
            if win32gui.GetAncestor(hwnd, 3) == self.hwnd:   # GA_ROOT
                return True
            root = self.hwnd
            while root:
                if root == hwnd:
                    return True
                root = win32gui.GetParent(root)
            return False
        except Exception:
            return False

    def window_at(self, sx: int, sy: int) -> int:
        """该屏幕坐标下最上层窗口的根句柄。"""
        try:
            import win32gui

            hwnd = win32gui.WindowFromPoint((int(sx), int(sy)))
            if not hwnd:
                return 0
            return win32gui.GetAncestor(hwnd, 3) or hwnd
        except Exception:
            return 0

    def target_pid(self) -> int:
        try:
            import win32process

            return int(win32process.GetWindowThreadProcessId(self.hwnd)[1])
        except Exception:
            return 0

    def hit_ok(self, sx: int, sy: int) -> bool:
        """点击点是否真的落在目标窗口上（没被广告/通知窗挡住）。"""
        return self.owns(self.window_at(sx, sy))

    def hit_report(self, sx: int, sy: int) -> str:
        try:
            import win32gui

            hwnd = win32gui.WindowFromPoint((int(sx), int(sy)))
            if not hwnd:
                return "无窗口"
            root = win32gui.GetAncestor(hwnd, 3) or hwnd
            title = win32gui.GetWindowText(root) or ""
            cls = win32gui.GetClassName(hwnd) or ""
            return f"hwnd={root} title={title!r} class={cls} mine={self.owns(hwnd)}"
        except Exception as exc:
            return f"查询失败 {exc}"

    # ---------------- 点击 ---------------- #
    def click(self, x: int, y: int) -> bool:
        """默认策略：严格全局点击（SetCursorPos + SendInput）。"""
        return self.click_global(x, y)

    def click_global(self, x: int, y: int) -> bool:
        """真实鼠标事件。SendInput 比 mouse_event 更容易被模拟器/容器接受。"""
        rect = self.region()
        if rect is None:
            return False
        sx, sy = int(rect.left + x), int(rect.top + y)
        user32 = ctypes.windll.user32
        user32.SetCursorPos(sx, sy)
        time.sleep(0.04)

        extra = ctypes.c_ulong(0)
        # 发送前再核一次：光标没走到位（被别的程序抢）就别点，免得误伤别的窗口
        pt = _POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        if abs(pt.x - sx) > 2 or abs(pt.y - sy) > 2:
            return False

        class _MI(ctypes.Structure):
            _fields_ = [
                ("dx", ctypes.c_long), ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong), ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
            ]

        class _INPUT(ctypes.Structure):
            class _U(ctypes.Union):
                _fields_ = [("mi", _MI)]

            _anonymous_ = ("u",)
            _fields_ = [("type", ctypes.c_ulong), ("u", _U)]

        inputs = (_INPUT * 2)()
        for i, flag in enumerate((0x0002, 0x0004)):          # LEFTDOWN / LEFTUP
            inputs[i].type = 0                                # INPUT_MOUSE
            inputs[i].mi.dx = 0
            inputs[i].mi.dy = 0
            inputs[i].mi.mouseData = 0
            inputs[i].mi.dwFlags = flag
            inputs[i].mi.time = 0
            inputs[i].mi.dwExtraInfo = ctypes.pointer(extra)
        user32.SendInput(2, ctypes.byref(inputs), ctypes.sizeof(_INPUT))
        return True

    def click_message(self, x: int, y: int) -> bool:
        """消息级点击：直接投递 WM_LBUTTONDOWN/UP 给该点下的窗口，无视遮挡与 z 序。

        访达式容器（应用宝/模拟器）里，合成鼠标事件常被丢弃；这条路径绕开输入队列，
        对「窗口被广告挡住」「非前台」两种场景都有效。
        """
        rect = self.region()
        if rect is None:
            return False
        try:
            import win32api
            import win32con
            import win32gui
        except ImportError:
            return False

        sx, sy = int(rect.left + x), int(rect.top + y)
        hwnd = win32gui.WindowFromPoint((sx, sy))
        if not hwnd:
            return False
        # 尽量下沉到真正渲染的子窗口
        try:
            child = win32gui.RealChildWindowFromPoint(hwnd, win32gui.ScreenToClient(hwnd, (sx, sy)))
            if child:
                hwnd = child
        except Exception:
            pass

        cx, cy = win32gui.ScreenToClient(hwnd, (sx, sy))
        lparam = win32api.MAKELONG(cx & 0xFFFF, cy & 0xFFFF)
        win32gui.PostMessage(hwnd, win32con.WM_MOUSEMOVE, 0, lparam)
        time.sleep(0.02)
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lparam)
        time.sleep(0.05)
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONUP, 0, lparam)
        return True

    def force_front(self) -> bool:
        """强力置前：TOPMOST 抬高再放下，能压过同进程的广告浮窗。"""
        if not self.hwnd:
            return False
        try:
            import win32con
            import win32gui

            if win32gui.IsIconic(self.hwnd):
                win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
                time.sleep(0.2)
            flags = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
            win32gui.SetWindowPos(self.hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, flags)
            win32gui.SetWindowPos(self.hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, flags)
            win32gui.BringWindowToTop(self.hwnd)
            self.focus()
            time.sleep(0.12)
            return win32gui.GetForegroundWindow() == self.hwnd
        except Exception as exc:
            self.log.debug("强力置前失败：%s", exc)
            return False

    def screen_to_client(self, x: int, y: int):
        rect = self.region()
        if rect is None:
            return x, y
        return x - rect.left, y - rect.top

    def close(self) -> None:
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception:
                pass
            self._mss = None


# --------------------------------------------------------------------------- #
# ADB
# --------------------------------------------------------------------------- #
def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, port)) == 0
    except Exception:
        return False


class AdbBackend:
    name = "adb"

    def __init__(self, cfg: Dict[str, Any], log) -> None:
        self.cfg = cfg
        self.log = log
        self.adb = cfg["adb"]["adb_path"] or "adb"
        self.device: Optional[str] = None

    def _run(self, args, timeout=20, text=False):
        return subprocess.run(
            [self.adb] + list(args),
            capture_output=True,
            timeout=timeout,
            text=text,
        )

    def attach(self) -> bool:
        try:
            self._run(["start-server"], timeout=15)
        except FileNotFoundError:
            self.log.debug("未找到 adb 可执行文件，跳过 adb 后端")
            return False
        except Exception as exc:
            self.log.debug("adb start-server 异常：%s", exc)
            return False

        ports = [int(p) for p in self.cfg["adb"]["ports"]]
        live = [p for p in ports if _port_open("127.0.0.1", p)]
        for port in live:
            try:
                self._run(["connect", f"127.0.0.1:{port}"], timeout=10)
            except Exception:
                pass
        if not live:
            return False

        try:
            out = self._run(["devices"], timeout=15, text=True).stdout
        except Exception:
            return False
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                self.device = parts[0]
                self.log.info("adb 设备已连接：%s", self.device)
                return True
        return False

    def grab(self) -> Optional[np.ndarray]:
        import cv2
        if not self.device and not self.attach():
            return None
        try:
            proc = self._run(["-s", self.device, "exec-out", "screencap", "-p"], timeout=25)
        except Exception as exc:
            self.log.warning("adb 截图失败：%s", exc)
            return None
        if proc.returncode != 0 or not proc.stdout:
            self.device = None
            return None
        img = cv2.imdecode(np.frombuffer(proc.stdout, np.uint8), cv2.IMREAD_COLOR)
        return img

    def click(self, x: int, y: int) -> bool:
        if not self.device:
            return False
        try:
            self._run(["-s", self.device, "shell", "input", "tap", str(int(x)), str(int(y))], timeout=15)
            return True
        except Exception as exc:
            self.log.warning("adb tap 失败：%s", exc)
            return False

    def focus(self) -> bool:
        return True  # adb 不需要前台

    # adb 走设备内部注入，没有窗口遮挡问题
    def owns(self, hwnd: int) -> bool:
        return True

    def window_at(self, sx: int, sy: int) -> int:
        return 0

    def hit_ok(self, sx: int, sy: int) -> bool:
        return True

    def hit_report(self, sx: int, sy: int) -> str:
        return "adb 后端（无遮挡概念）"

    def force_front(self) -> bool:
        return True

    def click_global(self, x: int, y: int) -> bool:
        return self.click(x, y)

    def click_message(self, x: int, y: int) -> bool:
        return self.click(x, y)

    def close(self) -> None:
        pass


def build_backend(cfg: Dict[str, Any], log):
    mode = str(cfg.get("backend", "auto")).lower()
    if mode == "adb":
        return AdbBackend(cfg, log)
    if mode == "win32":
        return Win32Backend(cfg, log)

    adb = AdbBackend(cfg, log)
    if adb.attach():
        log.info("后端：adb（推荐，无 DPI 干扰）")
        return adb
    log.info("后端：win32（adb 未探测到设备）")
    return Win32Backend(cfg, log)

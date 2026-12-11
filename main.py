# -*- coding: utf-8 -*-
"""知到（腾讯应用宝 PC 版 · 竖屏）自动观看主控。

答题策略默认 feedback：不需要知道答案。
    随便点一个选项 → 错了界面会标红并把正确选项高亮出来 → 点高亮那个 → 弹窗关闭。

状态机：
    MONITOR   —— 持续截图，判断是否暂停 / 结束
    QUIZ      —— 识别到弹题，按 feedback 循环试选项
    NOTICE    —— 识别到普通提示框（非题目），点确认/关闭
    FINISHED  —— 本节结束，找「下一节」入口
    STALLED   —— 视频区长时间静止，点画面唤醒 / 判定已结束
异常一律不退出主循环：记录日志 + 留截图 + 继续，直到超时或人工中止。
"""
from __future__ import annotations

import argparse
import ctypes
import logging
import os
import random
import sys
import time
from datetime import datetime
from itertools import combinations
from typing import Optional, Tuple

import cv2
import numpy as np

import feedback as fbmod
from capture import (
    build_backend,
    enable_dpi_awareness,
    is_elevated,
    process_elevated,
    relaunch_elevated,
)
from config import load_config
from detect import FrameGate, TemplateDetector
from logkit import setup_logging
from ocr_q import OcrEngine, dialog_state, find_close_target, find_confirm_target

NEXT_WORDS = ("下一节", "下一集", "下一个", "下一视频", "继续学习", "继续观看", "下一章", "下一课")


def _zh(flag) -> str:
    return {True: "管理员", False: "普通", None: "未知"}[flag if flag in (True, False, None) else None]


class Watcher:
    def __init__(self, cfg, log: logging.Logger, backend=None, ocr=None) -> None:
        self.cfg = cfg
        self.log = log
        self.event = logging.getLogger("zhidao.event")

        self.backend = backend if backend is not None else build_backend(cfg, log)
        self.detector = TemplateDetector(cfg, log)
        self.gate = FrameGate(cfg)
        self.ocr = ocr if ocr is not None else OcrEngine(cfg, log)

        self.frame_idx = 0
        self.answered = 0
        self.failed = 0
        self.started = time.time()

        self._static_since = None
        self._prev_strip = None
        self._last_heartbeat = time.time()
        self._finished_until = 0.0
        self._ended_reported = False
        self._size: Optional[Tuple[int, int]] = None
        self._ocr_cache: Optional[Tuple[float, list]] = None
        self._click_mode = "global"     # 上一轮真正生效的点击注入方式
        self._front_check_at = 0.0
        self._wake_try_at = 0.0         # 上次盲点画面唤醒的时间（防止把播放点成暂停）
        self._slowest_tick = 0.0        # 最慢单帧耗时，用来抓「主循环被卡住」

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        cfg = self.cfg
        self.log.info("=" * 74)
        self.log.info(
            "知到自动观看启动 | 后端=%s | dry_run=%s | 最长运行=%.1fh",
            self.backend.name,
            cfg["dry_run"],
            float(cfg["runtime"]["max_hours"]),
        )
        if not self._ensure_window():
            self.log.error("未找到目标窗口。请先打开知到/应用宝并保持窗口可见（不要最小化）。")
            return
        self._ensure_elevation()
        if cfg["window"].get("force_foreground", True) and not cfg["dry_run"]:
            if not self.backend.focus():
                self.log.warning("窗口置前失败，尝试强力置前")
                self.backend.force_front()
            report = self._front_report()
            if report:
                self.log.info("前台确认：%s", report)

        interval = 1.0 / max(0.2, float(cfg["runtime"]["fps"]))
        deadline = self.started + float(cfg["runtime"]["max_hours"]) * 3600

        self._warmup()

        try:
            while True:
                if time.time() > deadline:
                    self.log.info("到达最长运行时长，正常收工")
                    break
                if self._abort_by_mouse():
                    self.log.warning("鼠标停在屏幕左上角 → 触发紧急中止")
                    break
                tick_start = time.time()
                try:
                    self._tick()
                except Exception:
                    self.log.exception("单帧处理异常（已跳过）")
                    self._snapshot("exception")
                    time.sleep(2)
                cost = time.time() - tick_start
                if cost > self._slowest_tick:
                    self._slowest_tick = cost
                if cost > 8.0:
                    # 主循环被卡住的唯一嫌疑人是阻塞 I/O：控制台被点选、磁盘/杀毒扫描等
                    self.log.warning("单帧耗时 %.1f 秒，主循环疑似被阻塞（不是识别慢）", cost)
                time.sleep(max(0.05, interval - cost))
        except KeyboardInterrupt:
            self.log.warning("收到 Ctrl+C，退出")
        finally:
            self._cleanup()
            self._summary()

    def _warmup(self) -> None:
        """开机预热：OCR 首次调用要加载 3 个 onnx 模型，约 1.8s。

        不预热的话，第一道弹题出现时会白等近 2 秒，很容易错过一闪而过的反馈文案。
        """
        frame = self.backend.grab()
        if frame is None:
            return
        try:
            t0 = time.time()
            self.ocr.read(frame)
            self.log.info("OCR 预热完成（%.1f 秒）", time.time() - t0)
        except Exception as exc:
            self.log.warning("OCR 预热失败：%s", exc)

    def _ensure_window(self) -> bool:
        for attempt in range(1, 4):
            try:
                if self.backend.attach() and self.backend.grab() is not None:
                    return True
            except Exception as exc:
                self.log.warning("绑定窗口异常：%s", exc)
            self.log.info("第 %d 次绑定窗口失败，3 秒后重试", attempt)
            time.sleep(3)
        return False

    # ------------------------------------------------------------------ #
    # 权限与前台
    # ------------------------------------------------------------------ #
    def _ensure_elevation(self) -> None:
        """知到由应用宝容器启动，通常是管理员进程；UIPI 会静默丢弃低权限进程的合成输入。

        所以一旦发现「对方提权、自己没提权」，直接带 UAC 重启自己，否则后面所有点击
        都会「成功返回但不生效」——这正是「能看到题但鼠标不动」的根因。
        """
        if self.cfg["dry_run"] or not self.cfg["window"].get("auto_elevate", True):
            return
        pid = 0
        try:
            pid = int(self.backend.target_pid())  # type: ignore[attr-defined]
        except Exception:
            pid = 0
        mine = is_elevated()
        theirs = process_elevated(pid) if pid else None
        self.log.info("权限：本进程%s | 目标%s(pid=%s)", _zh(mine), _zh(theirs), pid or "-")

        if mine or not theirs:
            if not mine and theirs is None:
                self.log.warning("无法确认目标进程权限，若点击无效请用管理员身份运行")
            return

        self.log.warning("目标进程是管理员权限，本进程不是 → Windows 会拦截所有模拟点击")
        self.log.warning("正在申请管理员权限重启（会弹 UAC，请点「是」）…")
        argv = [os.path.abspath(sys.argv[0])] + sys.argv[1:]
        if relaunch_elevated(argv, os.getcwd()):
            self.log.info("已启动管理员实例，本进程退出")
            time.sleep(1.0)
            raise SystemExit(0)
        self.log.error("提权被拒绝或失败。请右键「以管理员身份运行」再启动脚本（或双击 run_as_admin.bat）")
        raise SystemExit(2)

    def _front_report(self) -> str:
        rect = self.backend.region()
        if rect is None:
            return ""
        cx, cy = rect.left + rect.width // 2, rect.top + rect.height // 2
        if self.backend.hit_ok(cx, cy):
            return "目标窗口在最前 ✅"
        return "仍被遮挡：" + self.backend.hit_report(cx, cy)

    def _keep_front(self) -> None:
        """周期性确认窗口没被广告浮窗盖住；被盖住就拉回最前。"""
        if self.cfg["dry_run"]:
            return
        period = float(self.cfg.get("click", {}).get("keep_front_seconds", 20))
        if period <= 0 or time.time() - self._front_check_at < period:
            return
        self._front_check_at = time.time()
        rect = self.backend.region()
        if rect is None:
            return
        cx, cy = rect.left + rect.width // 2, rect.top + rect.height // 2
        if self.backend.hit_ok(cx, cy):
            return
        info = self.backend.hit_report(cx, cy)
        self.log.warning("窗口被遮挡（%s），拉回最前", info)
        if not self.backend.force_front():
            self.log.warning("拉回失败，将改用消息级点击尝试绕过遮挡")


    # ------------------------------------------------------------------ #
    # 单帧
    # ------------------------------------------------------------------ #
    def _tick(self) -> None:
        self._keep_front()
        frame = self.backend.grab()
        if frame is None:
            self.log.warning("截图为空，重新绑定窗口")
            self.backend.attach()
            time.sleep(2)
            return

        self.frame_idx += 1
        self._size = (frame.shape[1], frame.shape[0])

        popup = self.detector.find(frame, "popup")
        safety_n = max(1, int(self.cfg["detect"]["safety_ocr_every_n"]))
        need_ocr = bool(popup) or self.gate.changed(frame) or (self.frame_idx % safety_n == 0)

        if need_ocr:
            lines, quiz = self.ocr.read_quiz(frame)
            if quiz and len(quiz.options) >= 2:
                if self._looks_like_console(quiz.stem):
                    # 知到被别的窗口（很常见的是控制台）盖住了，mss 抓到的是别人的画面。
                    # 这时绝不能按抓到的「题目」去点，否则会在错误窗口上乱点。
                    self.log.warning("题干像是抓到了别的窗口：%s → 拉回知到并跳过本轮", quiz.stem[:48])
                    self.backend.force_front()
                    self.gate.prev = None
                    time.sleep(1.0)
                    return
                self._handle_quiz(quiz, frame)
                return
            if popup and lines and dialog_state(lines) == "notice":
                target = find_confirm_target(lines)
                if target:
                    self.log.info("检测到提示框（非题目），点击确认 %s", target)
                    self._click(target)
                    time.sleep(float(self.cfg["action"]["after_click_wait"]))
                    self.gate.prev = None
                    return

        self._keep_playing(frame)

    def _keep_playing(self, frame: np.ndarray) -> None:
        play = self.detector.find(frame, "play")
        if play:
            self.log.info("检测到播放按钮（已暂停），点它继续 score=%.2f", play.score)
            self._click(play.center)
            time.sleep(float(self.cfg["action"]["after_click_wait"]))
            self._static_since = None
            self._wake_try_at = 0.0
            return

        finished = self.detector.find(frame, "finished")
        if finished:
            self._handle_finished(frame, finished)
            return

        if not self._is_static(frame):
            if self._static_since is not None:
                self.log.debug("画面恢复变化，退出静止状态")
            self._static_since = None
            self._ended_reported = False
            self._wake_try_at = 0.0
            self._heartbeat()
            return

        if self._static_since is None:
            self._static_since = time.time()
        idle = time.time() - self._static_since
        stall = float(self.cfg["runtime"]["stall_seconds"])
        ended = float(self.cfg["runtime"]["ended_seconds"])

        if idle >= stall:
            self._recover_static(frame, idle)

        if idle >= ended and not self._ended_reported:
            self._ended_reported = True
            self.log.warning("静止超过 %.0f 秒，判定本节可能已播完，尝试切下一节", idle)
            self._try_next(frame)

        self._heartbeat()

    def _front_ok(self) -> bool:
        rect = self.backend.region()
        if rect is None:
            return True
        try:
            return bool(self.backend.hit_ok(rect.left + rect.width // 2, rect.top + rect.height // 2))
        except Exception:
            return True

    def _looks_like_console(self, stem: str) -> bool:
        """题干里出现日志/终端特征词，说明截图不是知到（窗口被挡住了）。"""
        if not stem:
            return False
        low = stem.lower()
        marks = ("info ", "debug ", "warning ", "traceback", "zhidao", ".py", "> ", "c:\\", "error ")
        return any(m in low for m in marks)

    def _recover_static(self, frame: np.ndarray, idle: float) -> None:
        """画面静止时的恢复动作。

        铁律：**别把「点一下画面」当万能钥匙**。视频暂停时点画面是「继续播放」，
        但视频正在播、只是画面变化很小（PPT 讲解、纯音频页）时，点一下反而把它
        点成暂停。以前每 25 秒盲点一次，正好构成
        「点成暂停 → 静止 → 再点 → 播一下 → 又判静止」的死循环，视频长时间卡在原地。

        现在用两条硬证据判断「真的停住了」：

        ① **两帧逐像素完全相同**：正在播放的视频每帧都有解码噪声/鼠标/字幕，
           不可能整幅一模一样；一模一样只可能是暂停、卡死或黑屏。
        ② 播放按钮模板命中（在 _keep_playing 里已处理，走不到这里）。

        只有证据①成立才点，且仍有冷静期，避免真卡住时疯狂连点。
        """
        if self.cfg["dry_run"]:
            return

        if not self._front_ok():
            self.log.info("画面静止 %.0f 秒且窗口不在最前 → 拉回最前", idle)
            self.backend.force_front()
            time.sleep(0.5)

        if not self._frames_identical():
            self.log.debug("静止 %.0f 秒但两帧仍有细微差异（在播，只是画面变化小），不点", idle)
            return

        cooldown = float(self.cfg["runtime"].get("wake_cooldown_seconds", 8))
        since = time.time() - (self._wake_try_at or 0.0)
        if since < cooldown:
            self.log.debug("确认已停住，但距上次唤醒仅 %.0f 秒，暂不重复点击", since)
            return

        # 点之前再确认画面上没有弹窗：有弹窗时 resume_point 可能落在选项/按钮上
        try:
            if dialog_state(self.ocr.read(frame)) in ("quiz", "notice"):
                self.log.warning("画面停住但检测到弹窗，跳过唤醒点击（下一帧按答题流程处理）")
                return
        except Exception:
            pass

        self._wake_try_at = time.time()
        self.log.warning("画面已完全停住（两帧零差异）%.0f 秒，点一次画面恢复播放", idle)
        self._click(self._resume_point(frame))
        time.sleep(1.2)
        # 故意不重置 _static_since：让 idle 继续累计，才能走到「本节播完 → 切下一节」

    def _frames_identical(self) -> bool:
        """隔 0.35 秒抓两帧，看视频区是否逐像素完全一致（= 真的停住了）。"""
        try:
            a = self.backend.grab()
            time.sleep(0.35)
            b = self.backend.grab()
            if a is None or b is None or a.shape != b.shape:
                return False
            box = self._region_px(b, "video_region")
            if box:
                x1, y1, x2, y2 = box
                a = a[y1:y2, x1:x2]
                b = b[y1:y2, x1:x2]
            if a.size == 0:
                return False
            diff = cv2.absdiff(a, b).max(axis=2)
            return int(np.count_nonzero(diff > 6)) == 0
        except Exception:
            return False

    def _heartbeat(self) -> None:
        now = time.time()
        if now - self._last_heartbeat <= 300:
            return
        self._last_heartbeat = now
        self.log.info(
            "心跳 | 已运行 %.0f 分钟 | 已作答 %d | 失败 %d | 帧 %d | 最慢单帧 %.1fs",
            (now - self.started) / 60,
            self.answered,
            self.failed,
            self.frame_idx,
            self._slowest_tick,
        )

    # ------------------------------------------------------------------ #
    # 弹题入口
    # ------------------------------------------------------------------ #
    def _handle_quiz(self, quiz, frame: np.ndarray) -> None:
        if not self._quiz_trustworthy(quiz, frame):
            return
        if quiz.qtype == "multi":
            self._handle_quiz_multi(quiz, frame)
        else:
            self._handle_quiz_feedback(quiz, frame)

    def _quiz_trustworthy(self, quiz, frame: np.ndarray) -> bool:
        """点选项前的最后一道闸：选项看着就不像弹窗里的选项，就一律不点。

        实测事故：正常播放页被解析成一道题，选项落在底栏「问答」按钮上，
        一点就弹出问答面板，看起来像「脚本自己乱点」。解析层已经过滤了底栏，
        这里再挡一次——毕竟点错一次的代价是弹窗糊住整个播放器。
        """
        h = frame.shape[0] if frame is not None else 0
        if not h:
            return True
        bar = self.cfg["layout"].get("bottom_bar_region") or [0.0, 0.86, 1.0, 1.0]
        top, bottom = float(bar[1]), float(bar[3])
        for opt in quiz.options:
            ny = (opt.y + opt.h / 2.0) / float(h)
            if ny >= top or ny <= 0.04:
                self.log.warning(
                    "疑似误识别：选项 %s「%s」落在页面边缘 (y=%.2f)，不点它",
                    opt.letter, opt.text[:20], ny,
                )
                self._snapshot("fake_quiz")
                return False
        return True

    # ------------------------------------------------------------------ #
    # 策略一：试错 + 读反馈（默认，不需要知道答案）
    # ------------------------------------------------------------------ #
    def _handle_quiz_feedback(self, quiz, frame: np.ndarray) -> None:
        cfg = self.cfg["answer"]["feedback"]
        detail = " | ".join(f"{o.letter}.{o.text}" for o in quiz.options)
        self.log.info("弹题[%s]：%s", quiz.qtype, quiz.stem[:70])
        self.log.info("选项：%s", detail)
        self._snapshot("quiz")

        max_rounds = int(self.cfg["action"].get("max_option_rounds", 6))

        # 不存题库、不猜答案：从第一个选项开始挨个试
        order = list(range(len(quiz.options)))
        tried = set()

        for round_no in range(1, max_rounds + 1):
            pending = [i for i in order if i not in tried]
            if not pending:
                break
            idx = pending[0]
            tried.add(idx)
            opt = quiz.options[idx]

            self.log.info("第 %d 轮：点选项 %s.%s", round_no, opt.letter, opt.text[:26])
            if self.cfg["dry_run"]:
                self.log.info("[dry-run] 跳过点击")
                return

            if not self._click(opt.center, verify=True, label=f"选项{opt.letter}"):
                self.log.warning("选项 %s 点击未生效（被拦截或被遮挡），跳过", opt.letter)
                continue
            time.sleep(float(cfg.get("settle", 0.5)))

            result = self._watch_feedback(quiz)
            self.log.info("反馈：%s", result)

            if result.status == "closed":
                self._quiz_success(quiz, detail, opt.letter, "feedback-closed")
                return

            # 绿色高亮有两种含义，必须区分：
            #   ① 高亮项 == 刚点的项 → 真的答对了，只差把弹窗关掉
            #   ② 高亮项 != 刚点的项 → 界面在揭晓答案，得去点那一项
            if result.correct_index is not None:
                target = quiz.options[result.correct_index]

                if target.letter == opt.letter:
                    if self._finish_after_correct(quiz):
                        self._quiz_success(quiz, detail, opt.letter, "feedback-correct")
                        return
                    self.log.warning("已答对但弹窗关不掉，换下一个选项兜底")
                    continue

                self.log.info("正确项是 %s.%s → 点它", target.letter, target.text[:24])
                if not self._click(target.center, verify=True, label=f"正确项{target.letter}"):
                    self.log.warning("正确项 %s 点击未生效，换下一个选项", target.letter)
                    continue
                time.sleep(float(cfg.get("settle", 0.5)))
                if self._wait_closed(4.0) or self._finish_after_correct(quiz):
                    self._quiz_success(quiz, detail, target.letter, "feedback-highlight")
                    return
                self.log.warning("点了高亮项仍未关闭，换下一个选项")
                continue

            self.log.info("该选项不对（%s），换下一个", result.status)
            continue

        self._quiz_fail(quiz, detail)

    # ------------------------------------------------------------------ #
    # 多选题：勾选组合 → 提交 → 读反馈 → 用高亮纠正
    # ------------------------------------------------------------------ #
    def _handle_quiz_multi(self, quiz, frame: np.ndarray) -> None:
        """多选题：勾选一组 → 提交 → 读反馈。

        关键设计：勾选状态**自己记账**（selected 变量），不靠颜色反推。
        原因：答错后界面会把「正确项」标绿，但标绿 ≠ 已勾选。如果拿颜色当
        「已选中」来对齐，正确项永远显示"已勾选"而实际没勾，会死循环。
        """
        cfg = self.cfg["answer"]["feedback"]
        letters = quiz.letters()
        limit = int(self.cfg["action"].get("multi_rounds", 12))
        detail = " | ".join(f"{o.letter}.{o.text}" for o in quiz.options)

        self.log.info("弹题[多选题]：%s", quiz.stem[:70])
        self.log.info("选项：%s", detail)
        self._snapshot("quiz")

        # 组合从小到大穷举；多选正确项通常 2~3 个，先试小的命中更快
        queue: list = []
        for size in range(1, len(letters) + 1):
            for combo in combinations(letters, size):
                candidate = set(combo)
                if candidate not in queue:
                    queue.append(candidate)

        selected: set = set()      # 我们自己记账的勾选状态
        tried_labels: set = set()  # 已试过且确认错误的组合（用字符串，set 不可哈希）

        for round_no, candidate in enumerate(queue[:limit], start=1):
            label = "".join(sorted(candidate))
            if label in tried_labels:
                continue
            self.log.info("第 %d 轮：勾选 %s 并提交", round_no, label)
            if self.cfg["dry_run"]:
                self.log.info("[dry-run] 跳过点击")
                return

            selected = self._set_selection(quiz, selected, candidate)
            if not self._submit_multi():
                continue
            time.sleep(float(cfg.get("settle", 0.5)))

            result = self._watch_feedback(quiz)
            self.log.info("反馈：%s", result)

            if result.status == "closed":
                self._quiz_success(quiz, detail, label, "multi-closed")
                return

            # 绿色高亮 = 界面直接把正确项亮出来了（无论 judge 判对判错都先按它纠正）
            greens = set(self._green_letters(quiz, result))
            if greens:
                answer = "".join(sorted(greens))
                if answer == label:
                    # 提交的就是正确项却还没关：直接点关闭收尾
                    if self._finish_after_correct(quiz):
                        self._quiz_success(quiz, detail, answer, "multi-highlight")
                        return
                else:
                    self.log.info("正确项已高亮：%s → 重勾并提交", answer)
                    selected = self._set_selection(quiz, selected, greens)
                    if self._submit_multi():
                        time.sleep(float(cfg.get("settle", 0.5)))
                        if self._wait_closed(4.0) or self._finish_after_correct(quiz):
                            self._quiz_success(quiz, detail, answer, "multi-highlight")
                            return
                    self.log.warning("按高亮重勾仍未被接受，继续穷举")

            if result.status == "correct":
                if self._finish_after_correct(quiz):
                    self._quiz_success(quiz, detail, label, "multi-correct")
                    return

            tried_labels.add(label)
            self.log.info("组合 %s 不对，继续下一个", label)

        self._quiz_fail(quiz, detail)

    def _submit_multi(self) -> bool:
        if self._click_confirm():
            return True
        self.log.warning("未找到提交按钮，回车兜底")
        self._press_enter()
        return True

    def _green_letters(self, quiz, result, hit: float = 0.0) -> list:
        cfg = self.cfg["answer"]["feedback"]
        if not result or not result.states:
            return []
        out = []
        for i, opt in enumerate(quiz.options):
            if i < len(result.states) and fbmod.green_score(result.states[i], cfg) > 0:
                out.append(opt.letter)
        return out

    def _set_selection(self, quiz, current: set, wanted: set) -> set:
        """把勾选状态从 current 改到 wanted，只点差异项。

        返回记账后的状态。点击被安全区拦下就当场回滚该字母，避免记账失真。
        """
        for opt in quiz.options:
            letter = opt.letter
            in_cur, in_want = letter in current, letter in wanted
            if in_cur == in_want:
                continue
            self.log.info("  %s %s.%s", "勾选" if in_want else "取消勾选", letter, opt.text[:20])
            ok = self._click(opt.center, verify=True, label=f"勾选{letter}")
            time.sleep(0.35)
            if not ok:
                self.log.warning("  %s 点击被拦截，勾选状态未变更", letter)
                continue
            if in_want:
                current.add(letter)
            else:
                current.discard(letter)
        return current

    def _watch_feedback(self, quiz) -> fbmod.Feedback:
        """点完选项后持续轮询：文案一闪而过，单次截图很容易错过。

        性能约束（实测）：OCR 一次 350~460ms，且缩放对它几乎无效
        （检测模型内部固定缩放到 limit_side_len）。所以轮询不能每圈都 OCR：
        颜色判定只要十几毫秒，每圈都跑；OCR 抽帧跑（默认每 3 圈），
        专门负责抓一闪而过的「答题正确/错误/正确答案：X」。
        """
        cfg = self.cfg["answer"]["feedback"]
        poll = float(cfg.get("poll", 0.45))
        watch = float(cfg.get("watch", 4.0))
        ocr_every = max(1, int(cfg.get("ocr_every", 3)))
        time.sleep(float(cfg.get("settle", 0.5)))

        deadline = time.time() + watch
        last = fbmod.Feedback("unknown", None, "未见反馈")
        i = 0

        while time.time() < deadline:
            loop_start = time.time()
            frame = self.backend.grab()
            if frame is None:
                time.sleep(poll)
                continue

            # ① 颜色：便宜，每圈都算，多选题还要靠它纠正答案
            states, green_blobs, red_blobs = fbmod.analyze_options(frame, quiz.options, cfg)
            judged = fbmod.judge(states, cfg)
            if judged.correct_index is not None or judged.status in ("correct", "wrong"):
                self._save_fb_debug(frame, quiz.options, states, green_blobs, red_blobs)
                return judged

            # ② OCR：贵，抽帧跑
            if i % ocr_every == 0:
                lines = self.ocr.read(frame)
                self._ocr_cache = (time.time(), lines)

                if not self._dialog_open(frame, lines):
                    return fbmod.Feedback("closed", None, "弹窗已关闭")

                status, letter = fbmod.parse_text_signals("".join(l.text for l in lines))
                idx = quiz.index_of_letter(letter)
                if status == "correct":
                    return fbmod.Feedback("correct", idx, "文案命中：答题正确")
                if status == "wrong":
                    judged.status = "wrong"
                    judged.correct_index = idx   # 文案里直接给了正确字母
                    judged.note = f"{judged.note} | 文案=wrong/{letter or '-'}"
                    self._save_fb_debug(frame, quiz.options, states, green_blobs, red_blobs)
                    return judged

            last = judged
            i += 1
            rest = poll - (time.time() - loop_start)
            if rest > 0:
                time.sleep(rest)
        return last

    def _save_fb_debug(self, frame, options, states, green_blobs, red_blobs) -> None:
        if not self.cfg["answer"]["feedback"].get("debug"):
            return
        try:
            canvas = fbmod.debug_image(frame, options, states, green_blobs, red_blobs)
            os.makedirs(self.shot_dir, exist_ok=True)
            name = f"{datetime.now():%Y%m%d_%H%M%S}_fb.png"
            ok, buf = cv2.imencode(".png", canvas)
            if ok:
                buf.tofile(os.path.join(self.shot_dir, name))
                self.log.debug("反馈判定图：%s", name)
        except Exception as exc:
            self.log.debug("反馈判定图保存失败：%s", exc)

    @staticmethod
    def _fingerprint(frame: np.ndarray) -> np.ndarray:
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36))

    def _finish_after_correct(self, quiz) -> bool:
        """答对后收尾：**直接点右上角关闭**。

        知到每节只弹一道题，答完没有「下一题」，以前那套
        「先等自动关 → 点下一题 → 20 秒后再点关闭」纯属白等 10 多秒，
        期间视频一直停着。现在只做三件事：
          ① 等 2.5 秒看它是否自己关（答对后常有「回答正确」动画）
          ② 点右上角 ✕
          ③ 还没关就点「确定/提交」兜底
        """
        if self._wait_closed(2.5):
            return True
        if self.cfg["dry_run"]:
            return False

        for attempt in range(1, 3):
            frame = self.backend.grab()
            if frame is None:
                time.sleep(0.5)
                continue
            lines = self.ocr.read(frame)
            close_at = find_close_target(lines, frame.shape[0])
            if close_at:
                self.log.info("点右上角「关闭」结束弹题（第 %d 次）", attempt)
                self._click(close_at)
                time.sleep(0.8)
                if self._wait_closed(2.5):
                    return True
            # 兜底：有的弹窗只有「确定 / 我知道了」
            if self._click_confirm(exclude=("关闭", "下一题")):
                time.sleep(0.8)
                if self._wait_closed(2.5):
                    return True
            time.sleep(0.4)
        return False

    def _ocr_cached(self, frame: np.ndarray, ttl: float = 0.6):
        """带 TTL 的 OCR 缓存。OCR 一次 400ms 左右，短时间重复调用纯属浪费。"""
        now = time.time()
        if self._ocr_cache and now - self._ocr_cache[0] <= ttl:
            return self._ocr_cache[1]
        lines = self.ocr.read(frame)
        self._ocr_cache = (now, lines)
        return lines

    def _dialog_open(self, frame: np.ndarray, lines=None) -> bool:
        if self.detector.exists("popup"):
            return self.detector.find(frame, "popup") is not None
        if lines is None:
            lines = self._ocr_cached(frame)
        return dialog_state(lines) == "quiz"

    def _dialog_open_any(self) -> bool:
        frame = self.backend.grab()
        if frame is None:
            return True
        return self._dialog_open(frame)

    def _click_confirm(self, exclude=()) -> bool:
        """找确定/提交按钮；默认也接受「关闭」，但收尾阶段会显式排除它。"""
        frame = self.backend.grab()
        if frame is None:
            return False
        target = find_confirm_target(self.ocr.read(frame), exclude=exclude)
        if target is None and not exclude:
            hit = self.detector.find(frame, "confirm")
            if hit:
                target = hit.center
        if target is None:
            return False
        self._click(target)
        return True

    def _wait_closed(self, timeout: float = 4.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame = self.backend.grab()
            if frame is not None and not self._dialog_open(frame, self._ocr_cached(frame, 0.3)):
                return True
            time.sleep(0.5)
        return False

    def _quiz_success(self, quiz, detail: str, letter: str, source: str) -> None:
        self.answered += 1
        self.event.info(
            "作答成功 | 题型=%s | 题干=%s | 选项=%s | 答案=%s | 来源=%s",
            quiz.qtype, quiz.stem, detail, letter, source,
        )
        self.log.info("弹题已关闭，继续播放（累计 %d 题）", self.answered)
        self.gate.prev = None
        self._static_since = None
        self._ended_reported = False

    def _quiz_fail(self, quiz, detail: str) -> None:
        self.failed += 1
        self.log.error("弹题处理失败，转人工 | 题干=%s | 选项=%s", quiz.stem, detail)
        self.event.info("作答失败 | 题干=%s | 选项=%s | 原因=所有选项都试过仍未关闭", quiz.stem, detail)
        self._snapshot("quiz_failed")
        if self.cfg["runtime"].get("beep", True):
            self._beep()
        if str(self.cfg["answer"]["fallback"]) == "pause_and_alert":
            self.log.error("暂停 90 秒等待人工介入，之后继续尝试")
            time.sleep(90)

    # ------------------------------------------------------------------ #
    # 本节结束
    # ------------------------------------------------------------------ #
    def _handle_finished(self, frame: np.ndarray, match) -> None:
        if time.time() < self._finished_until:
            return
        self._finished_until = time.time() + 20
        self.log.info("检测到本节结束标记 score=%.2f", match.score)
        if self.cfg["dry_run"] or not self.cfg["action"].get("auto_next", True):
            return
        self._try_next(frame)

    def _try_next(self, frame: np.ndarray) -> None:
        if not self.cfg["action"].get("auto_next", True) or self.cfg["dry_run"]:
            return
        lines = self.ocr.read(frame)
        for line in lines:
            text = line.text.replace(" ", "")
            if len(text) <= 8 and any(word in text for word in NEXT_WORDS):
                self.log.info("进入下一节：%s", text)
                self._click(line.center)
                time.sleep(2.5)
                self._ended_reported = False
                self._static_since = None
                return
        self.log.warning("未找到「下一节」入口，请确认课程列表里还有后续视频")

    # ------------------------------------------------------------------ #
    # 基础能力
    # ------------------------------------------------------------------ #
    def _region_px(self, frame: np.ndarray, key: str):
        ratios = self.cfg["layout"].get(key)
        if not ratios:
            return None
        h, w = frame.shape[:2]
        return (int(w * float(ratios[0])), int(h * float(ratios[1])),
                int(w * float(ratios[2])), int(h * float(ratios[3])))

    def _in_forbidden(self, x: int, y: int) -> bool:
        if not self._size:
            return False
        w, h = self._size
        if w <= 0 or h <= 0:
            return False
        nx, ny = x / float(w), y / float(h)
        for key in ("toolbar_region", "title_region", "bottom_bar_region"):
            ratios = self.cfg["layout"].get(key)
            if not ratios:
                continue
            if ratios[0] <= nx <= ratios[2] and ratios[1] <= ny <= ratios[3]:
                return True
        return False

    def _click(self, point, verify: bool = False, label: str = "") -> bool:
        """点击，并保证它真的落到了目标窗口上。

        verify=True 时还会对比点击前后的像素：界面没变化就换下一种注入方式重试。
        这一步很关键——应用宝 PC 版是容器窗口，被广告浮窗挡住、或容器丢弃合成
        输入时，全局点击会「成功返回但不生效」，不校验就会像什么都没做。
        """
        x, y = int(point[0]), int(point[1])
        if self.cfg["dry_run"]:
            self.log.debug("[dry-run] click (%d,%d)", x, y)
            return True
        if self._in_forbidden(x, y):
            self.log.warning("目标 (%d,%d) 落在工具条/标题栏/底栏安全区，已拒绝点击", x, y)
            return False

        jitter = int(self.cfg["action"].get("click_jitter_px", 0))
        if jitter > 0 and not verify:
            x += random.randint(-jitter, jitter)
            y += random.randint(-jitter, jitter)

        ccfg = self.cfg.get("click", {})
        rect = self.backend.region()
        if rect is None:
            self.log.warning("窗口矩形取不到，点击取消")
            return False
        sx, sy = rect.left + x, rect.top + y

        # ① 被遮挡就先抢前台，抢不回来也不硬点（否则会误点广告）
        if not self.backend.hit_ok(sx, sy):
            self.log.warning("点击点被遮挡：%s", self.backend.hit_report(sx, sy))
            self._recover_front()

        before = None
        if verify:
            time.sleep(max(0.0, float(self._jitter(*self.cfg["action"]["delay_before_click"]))))
            frame = self.backend.grab()
            before = self._patch(frame, x, y, ccfg) if frame is not None else None
        else:
            time.sleep(self._jitter(*self.cfg["action"]["delay_before_click"]))

        for name in self._click_order():
            ok = self._inject(name, x, y)
            if not ok:
                self.log.debug("注入方式 %s 未执行成功", name)
                continue
            if not verify:
                self._click_mode = name
                return True

            time.sleep(float(ccfg.get("verify_wait", 0.45)))
            frame2 = self.backend.grab()
            after = self._patch(frame2, x, y, ccfg) if frame2 is not None else None
            if before is None or after is None or before.shape != after.shape:
                self._click_mode = name
                return True
            changed = int(np.count_nonzero(cv2.absdiff(before, after).max(axis=2) > int(ccfg.get("verify_pixel_delta", 18))))
            if changed >= int(ccfg.get("verify_changed_px", 30)):
                if name != self._click_mode:
                    self.log.info("点击生效方式：%s（%s 处像素变化 %d）", name, label or "目标", changed)
                self._click_mode = name
                return True
            self.log.debug("%s 注入后界面无变化（变化像素 %d），换下一种方式", name, changed)

        self.log.error("所有点击方式都没能让界面响应（目标 %s）", label or f"({x},{y})")
        return False

    def _click_order(self) -> list:
        """上次生效的方式优先，避免每次都从头试。"""
        base = list(self.cfg.get("click", {}).get("order", ["global", "message", "focus_global"]))
        if self._click_mode in base:
            base.remove(self._click_mode)
            base.insert(0, self._click_mode)
        return base

    def _inject(self, name: str, x: int, y: int) -> bool:
        if name == "message":
            return self.backend.click_message(x, y)
        if name == "focus_global":
            self._recover_front()
            return self.backend.click_global(x, y)
        return self.backend.click_global(x, y)

    def _patch(self, frame, x: int, y: int, ccfg: dict):
        """点击生效校验用的对比图。

        比整帧而不是「点击点附近」：知到的反馈既可能是选项徽标变色，也可能是底部那行
        「回答错误 / 正确答案：C」的文案，只截点击点附近会两者都漏。
        视频区如果还在动，最坏结果是「误判成点击已生效」——退化成不校验，不会误伤逻辑。
        """
        if frame is None:
            return None
        return frame.copy()

    def _recover_front(self, tries: int = 2) -> bool:
        """把目标窗口拉回最前。抢不到就记一条，让调用方决定换注入方式。"""
        for _ in range(max(1, tries)):
            if self.backend.force_front():
                return True
            time.sleep(0.25)
        self.log.warning("目标窗口置前失败，改用消息级点击绕开遮挡")
        return False


    @staticmethod
    def _jitter(low: float, high: float) -> float:
        low, high = float(low), float(high)
        if high <= low:
            return max(0.0, low)
        return random.uniform(low, high)

    @staticmethod
    def _press_enter() -> None:
        try:
            user32 = ctypes.windll.user32
            user32.keybd_event(0x0D, 0, 0, 0)
            time.sleep(0.05)
            user32.keybd_event(0x0D, 0, 2, 0)
        except Exception:
            pass

    @staticmethod
    def _beep() -> None:
        try:
            import winsound
            winsound.Beep(880, 350)
        except Exception:
            pass

    def _resume_point(self, frame: np.ndarray):
        ratios = self.cfg["layout"].get("resume_point") or [0.45, 0.20]
        h, w = frame.shape[:2]
        return int(w * float(ratios[0])), int(h * float(ratios[1]))

    def _is_static(self, frame: np.ndarray) -> bool:
        box = self._region_px(frame, "video_region")
        if box is None:
            h, w = frame.shape[:2]
            box = (0, int(h * 0.06), w, int(h * 0.36))
        x1, y1, x2, y2 = box
        crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
        if crop.size == 0:
            return False
        small = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (96, 54))
        prev, self._prev_strip = self._prev_strip, small
        if prev is None:
            return False
        return float(np.mean(cv2.absdiff(small, prev))) < 1.2

    def _abort_by_mouse(self) -> bool:
        if not self.cfg["runtime"].get("abort_on_mouse_corner", True):
            return False
        if sys.platform != "win32":
            return False
        try:
            class _Point(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            pt = _Point()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return pt.x <= 1 and pt.y <= 1
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    # 取证与收尾
    # ------------------------------------------------------------------ #
    @property
    def shot_dir(self) -> str:
        return os.path.join(self.cfg["_paths"]["logs"], "shots")

    def _snapshot(self, tag: str) -> None:
        if not self.cfg["runtime"].get("screenshot_on_error", True):
            return
        try:
            frame = self.backend.grab()
            if frame is None:
                return
            os.makedirs(self.shot_dir, exist_ok=True)
            name = f"{datetime.now():%Y%m%d_%H%M%S}_{tag}.png"
            path = os.path.join(self.shot_dir, name)
            ok, buf = cv2.imencode(".png", frame)
            if ok:
                buf.tofile(path)
                self.log.debug("截图已保存：%s", path)
        except Exception as exc:
            self.log.debug("截图失败：%s", exc)

    def _cleanup(self) -> None:
        days = int(self.cfg["runtime"].get("screenshot_keep_days", 3))
        cutoff = time.time() - days * 86400
        try:
            if os.path.isdir(self.shot_dir):
                for name in os.listdir(self.shot_dir):
                    path = os.path.join(self.shot_dir, name)
                    if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                        os.remove(path)
        except Exception as exc:
            self.log.debug("清理旧截图失败：%s", exc)
        try:
            self.backend.close()
        except Exception:
            pass

    def _summary(self) -> None:
        elapsed = time.time() - self.started
        self.log.info("-" * 74)
        self.log.info(
            "收工 | 运行 %d 分 %d 秒 | 处理帧 %d | 作答成功 %d | 失败 %d",
            int(elapsed // 60), int(elapsed % 60), self.frame_idx, self.answered, self.failed,
        )
        self.event.info(
            "会话结束 | 时长=%d秒 | 作答成功=%d | 失败=%d | 帧数=%d",
            int(elapsed), self.answered, self.failed, self.frame_idx,
        )
        self.log.info("日志：%s", self.cfg["_paths"]["logs"])


def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="知到自动观看 + 弹题应答")
    parser.add_argument("-c", "--config", default=os.path.join(here, "config.yaml"), help="配置文件路径")
    parser.add_argument("--dry-run", action="store_true", help="只识别不点击，用于空跑验证")
    parser.add_argument("--backend", choices=["auto", "win32", "adb"], help="覆盖截图后端")
    parser.add_argument("--hours", type=float, help="覆盖最长运行小时数")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    if args.dry_run:
        cfg["dry_run"] = True
    if args.backend:
        cfg["backend"] = args.backend
    if args.hours:
        cfg["runtime"]["max_hours"] = float(args.hours)

    enable_dpi_awareness()
    log = setup_logging(cfg)
    log.info("控制台防卡死：快速编辑模式已关闭（点选窗口不会再把脚本挂住）")

    Watcher(cfg, log).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Capture, recognition and match processing for the desktop interface."""

import gc
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from threading import Event

import numpy as np

from . import confirmation, conversion, settings, tier_rules
from .vision.merge import MatchSession
from .settlement_board import SettlementBoardReader
from .events import MatchSaved, OcrStatus, ScanSettings, ScanUpdate
from .pipeline import FramePipeline
from .windows import is_game_foreground, process_private_bytes


logger = logging.getLogger(__name__)
_TRT_PRIVATE_LIMIT = 6 * 1024**3


def _scan_period(stage, timer, timing):
    if stage in ("idle", "lobby", "other"):
        return timing["idle_period"]
    if stage == "final_bid" and timer is not None and 0 < timer <= settings.FINAL_BID_SNIPE_SECONDS:
        return timing["final_window_period"]
    if stage in ("clue_bid", "final_bid", "settle", conversion.STAGE, confirmation.STAGE):
        return timing["bid_period"]
    return timing["active_period"]


class ScanWorker:
    def __init__(self, capture_factory, create_ocr, vision, engine, store):
        self.capture_factory = capture_factory
        self.create_ocr = create_ocr
        self._active_ocr = None
        self.vision = vision
        self.engine = engine
        self.events = SimpleQueue()
        self.options = ScanSettings()
        self.stop_event = Event()
        self.session = MatchSession(store, self._match_saved, SettlementBoardReader(vision.templates).read)
        self.pipeline = FramePipeline(self.session, engine)

    def _match_saved(self, record):
        self.engine.reload_cell_ev(record["tier"])
        self.events.put(MatchSaved(record))

    def configure(self, options: ScanSettings):
        self.options = options

    def stop(self):
        self.stop_event.set()

    def run(self):
        try:
            with self.capture_factory() as capture, ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="settlement-vision"
            ) as settlement:
                self.session.submit_settlement = settlement.submit
                try:
                    self._scan(capture)
                finally:
                    self.session.finish_settlement()
                    self.session.submit_settlement = None
        except Exception as error:
            logger.exception("Capture worker stopped")
            self.events.put(ScanUpdate("无法开始识别", str(error), "#ff6666"))
        finally:
            self._detach_ocr()

    def _open_ocr(self, device):
        result = self.create_ocr(device)
        self._active_ocr = result[0]
        return result

    def _scan(self, capture):
        previous = self.options
        ocr, backend, accelerated, fallback = self._open_ocr(previous.ocr_device)
        reported_backend = backend
        rule = tier_rules.get_tier_rule(previous.tier)
        self.events.put(OcrStatus(backend))
        self.events.put(
            ScanUpdate(
                "等待拍卖大厅",
                fallback
                or f"当前场次 {rule.name} · {backend} · 每格均价 {self.engine.get_cell_ev(previous.tier):,.0f}",
                "#ffb86c" if fallback else "#66d9ef",
            )
        )
        last_thumb = None
        last_stage = "idle"
        last_full_ts = 0.0
        window_found = None
        previous_rect = None
        logger.info("扫描线程已启动 | 初始配置=%s", previous)

        while not self.stop_event.is_set():
            self.session.poll_settlement()
            options = self.options
            if options.ocr_device != previous.ocr_device:
                logger.info(
                    "切换识别配置 | device: %s -> %s",
                    previous.ocr_device,
                    options.ocr_device,
                )
                self._detach_ocr()
                ocr = None
                gc.collect()
                ocr, backend, accelerated, fallback = self._open_ocr(options.ocr_device)
                reported_backend = backend
                self.events.put(OcrStatus(backend))
                if fallback:
                    self.events.put(
                        ScanUpdate("GPU 加速不可用，已回退 CPU", fallback, "#ffb86c")
                    )
            if options != previous:
                if options.paused != previous.paused:
                    logger.info("扫描状态变更 | %s", "已暂停" if options.paused else "已恢复")
                last_thumb = None
                previous = options
            if options.paused:
                self.session.clear_settlement_observation()
                self.stop_event.wait(0.5)
                continue

            started = time.monotonic()
            rect = capture.locate()
            if rect != previous_rect:
                self.session.clear_settlement_observation()
                previous_rect = rect
            if not rect:
                if window_found is not False:
                    logger.info("未找到游戏窗口，等待《绝区零》窗口模式启动…")
                    window_found = False
                self.events.put(
                    ScanUpdate("未找到游戏窗口", "请打开绝区零的窗口模式", "#888888")
                )
                last_thumb = None
                self.stop_event.wait(1.8)
                continue
            if window_found is not True:
                logger.info("已锁定游戏窗口 | 分辨率=%dx%d", rect["width"], rect["height"])
                window_found = True

            preset = settings.SCAN_TIMING
            period = preset["active_period"]
            try:
                if ocr is None:
                    # The failed frame's traceback has gone out of scope by now.
                    gc.collect()
                    ocr, backend, accelerated, _ = self._open_ocr("cpu")
                    backend += " (内存保护)"
                    reported_backend = backend
                    self.events.put(OcrStatus(backend))
                if accelerated and backend.startswith("TRT-RTX"):
                    private = process_private_bytes()
                    if private is not None:
                        private += ocr.worker_private_bytes()
                    if private is not None and private >= _TRT_PRIVATE_LIMIT:
                        raise MemoryError(f"进程私有提交已达 {private / 1024**3:.2f} GiB")
                t_grab0 = time.monotonic()
                captured_in_foreground = is_game_foreground(rect)
                img, thumb = capture.grab(rect)
                grab_ms = int((time.monotonic() - t_grab0) * 1000)
                if self.stop_event.is_set():
                    break
                if (
                    last_thumb is not None
                    and last_thumb.shape == thumb.shape
                    and last_stage in ("idle", "lobby", "other")
                    and started - last_full_ts < preset["static_win"]
                    and float(np.abs(thumb - last_thumb).mean()) < 0.8
                ):
                    logger.debug("静态帧跳过 | stage=%s grab=%dms", last_stage, grab_ms)
                    self.stop_event.wait(max(preset["min_pause"], preset["idle_period"] - (time.monotonic() - started)))
                    continue
                last_thumb = thumb
                last_full_ts = started
                t_vis0 = time.monotonic()
                before_retries = getattr(ocr, "cpu_retries", 0)
                state = self.vision.parse_screen(img, ocr)
                vis_ms = int((time.monotonic() - t_vis0) * 1000)
                cpu_retries = getattr(ocr, "cpu_retries", 0) - before_retries
                frame_backend = f"{backend} · CPU补算" if cpu_retries else backend
                if frame_backend != reported_backend:
                    reported_backend = frame_backend
                    self.events.put(OcrStatus(frame_backend))
                prev_stage = last_stage
                last_stage = state.get("stage") or "idle"
                t_adv0 = time.monotonic()
                update = self._process_state(
                    img, state, last_stage, rect, started, frame_backend, options,
                    t_grab0, captured_in_foreground,
                )
                adv_ms = int((time.monotonic() - t_adv0) * 1000)
                total_ms = int((time.monotonic() - started) * 1000)
                board = state.get("board") or {}
                items_n = len(board.get("items") or [])
                ev = update.ev_data or {}
                stage_tag = (
                    f"{prev_stage}->{last_stage}" if prev_stage != last_stage else last_stage
                )
                ev_tag = ""
                if ev.get("ev_total"):
                    ev_tag = f" | EV={ev['ev_total']:,.0f}"
                    if ev.get("max_bid") is not None:
                        ev_tag += f" 上限={ev['max_bid']:,.0f}"
                timer_tag = ""
                if state.get("timer") is not None:
                    timer_tag = f" 倒计时={state['timer']}s"
                hint_tag = ""
                if update.action_hints:
                    hint_tag = " | 框选=" + ",".join(
                        h.key for h in update.action_hints if not h.secondary
                    )
                cache = getattr(self.vision, "cache", None)
                cache_tag = ""
                if cache is not None:
                    snap = cache.snapshot()
                    cache_tag = (
                        f" | 缓存: 棋盘 {snap['board_hit']}/{snap['board_hit'] + snap['board_miss']}"
                        f" OCR {snap['ocr_hit']}/{snap['ocr_hit'] + snap['ocr_miss']}"
                        f" 图鉴 {snap['art_hit']}/{snap['art_hit'] + snap['art_miss']}"
                        f" 快速读秒 {snap['timer_fast']}"
                    )
                logger.info(
                    "帧链路 | stage=%s%s | 耗时: 截图=%dms 视觉OCR=%dms 后处理=%dms 总计=%dms 年龄=%dms"
                    " | 棋盘=%d件 线索=%d%s%s%s | 建议=%s",
                    stage_tag,
                    timer_tag,
                    grab_ms,
                    vis_ms,
                    adv_ms,
                    total_ms,
                    update.age_ms,
                    items_n,
                    len(self.session.text_clues),
                    ev_tag,
                    hint_tag,
                    cache_tag,
                    update.head,
                )
                self.events.put(update)
                period = _scan_period(last_stage, update.timer, preset)
            except MemoryError as error:
                self.session.clear_settlement_observation()
                last_thumb = None
                logger.exception("识别内存不足 | backend=%s", backend)
                if accelerated:
                    self._detach_ocr()
                    ocr = None
                    accelerated = False
                    self.events.put(ScanUpdate("内存不足，正在切换 CPU", str(error), "#ffb86c"))
                else:
                    self.events.put(ScanUpdate("内存不足，稍后重试", str(error), "#ff6666"))
                    self.stop_event.wait(2.0)
                continue
            except Exception as error:
                self.session.clear_settlement_observation()
                logger.exception("Could not process a captured frame")
                self.events.put(ScanUpdate("识别出错", str(error), "#ff6666"))
            self.stop_event.wait(max(preset["min_pause"], period - (time.monotonic() - started)))

    def _detach_ocr(self):
        engine, self._active_ocr = self._active_ocr, None
        if hasattr(engine, "close"):
            engine.close()
        cache = getattr(self.vision, "cache", None)
        if cache is not None:
            cache.activate_ocr(None)

    def _process_state(
        self, img, state, stage, rect, started, backend, options,
        captured_at=0.0, captured_in_foreground=False,
    ):
        """编排已下沉到 pipeline：视觉维护信息 → 求解器求解 → 执行器回执。"""
        return self.pipeline.process(
            img, state, stage, rect, started, backend, options,
            captured_at, captured_in_foreground,
        )

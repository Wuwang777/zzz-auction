"""Run the HTML interface and scan worker in one Windows process."""

import ctypes
import ctypes.wintypes as wt
import json
import logging
import sys
from dataclasses import replace
from queue import Empty
from threading import Event, Lock, Thread, Timer
from time import monotonic, sleep

import webview

from .executor.overlay import GameOverlay
from .scanner import MatchSaved, OcrStatus, ScanUpdate
from .settings import RISK_PRESETS
from .executor.click import Takeover, VK_F4
from .web_data import load_detail, load_history, ready_payload, replay_update, update_payload
from .windows import client_rect, find_game_window


logger = logging.getLogger(__name__)
user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetForegroundWindow.restype = wt.HWND
user32.SetForegroundWindow.argtypes = (wt.HWND,)
user32.ShowWindowAsync.argtypes = (wt.HWND, ctypes.c_int)
user32.RegisterHotKey.argtypes = (wt.HWND, ctypes.c_int, wt.UINT, wt.UINT)
user32.UnregisterHotKey.argtypes = (wt.HWND, ctypes.c_int)
user32.PeekMessageW.argtypes = (
    ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT,
)
user32.SetWindowPos.argtypes = (
    wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT
)
user32.MonitorFromRect.argtypes = (ctypes.POINTER(wt.RECT), wt.DWORD)
user32.MonitorFromRect.restype = wt.HMONITOR
user32.GetWindowRect.argtypes = (wt.HWND, ctypes.POINTER(wt.RECT))
user32.IsIconic.argtypes = (wt.HWND,)
user32.IsZoomed.argtypes = (wt.HWND,)

MIN_WINDOW_SIZE = (340, 480)
RESIZE_EDGES = {"n", "s", "e", "w", "ne", "nw", "se", "sw"}
TAKEOVER_HOTKEY_ID = 1
WM_HOTKEY = 0x0312
MOD_NOREPEAT = 0x4000
GEOMETRY_FIELDS = ("x", "y", "width", "height")
GEOMETRY_SAVE_DELAY = 0.35


class MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("size", wt.DWORD), ("monitor", wt.RECT), ("work_area", wt.RECT), ("flags", wt.DWORD),
    ]


user32.GetMonitorInfoW.argtypes = (wt.HMONITOR, ctypes.POINTER(MonitorInfo))


def _hwnd(window):
    return window.native.Handle.ToInt64()


def _restore_geometry(hwnd, saved):
    x, y, width, height = (saved[key] for key in GEOMETRY_FIELDS)
    rect = wt.RECT(x, y, x + width, y + height)
    monitor = user32.MonitorFromRect(ctypes.byref(rect), 2)
    info = MonitorInfo(ctypes.sizeof(MonitorInfo))
    if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return
    work = info.work_area
    width = min(width, work.right - work.left)
    height = min(height, work.bottom - work.top)
    x = max(work.left, min(x, work.right - width))
    y = max(work.top, min(y, work.bottom - height))
    user32.SetWindowPos(hwnd, None, x, y, width, height, 0x0014)


class Desktop:
    def __init__(self, ui, root, store, engine, adapters, worker):
        self.ui = ui
        self.root = root
        self.store = store
        self.engine = engine
        self.adapters = adapters
        self.worker = worker
        self.prefs = store.load_prefs()
        self.overlay_enabled = bool(self.prefs.get("game_overlay", True))
        self.connected = Event()
        self.closing = Event()
        self.closed = Event()
        self.settings_lock = Lock()
        self.geometry_lock = Lock()
        self.geometry_timer = None
        self.geometry_changed_at = 0.0
        self.geometry_ready = False
        self.saved_geometry = self.prefs.get("window_geometry")
        if not (
            isinstance(self.saved_geometry, dict)
            and all(type(self.saved_geometry.get(key)) is int for key in GEOMETRY_FIELDS)
            and all(abs(self.saved_geometry[key]) <= 100_000 for key in GEOMETRY_FIELDS)
            and min(self.saved_geometry["width"], self.saved_geometry["height"]) > 0
        ):
            self.saved_geometry = None
        self.takeover = Takeover(self.prefs.get("takeover_final_bid_seconds"))
        self.scan_thread = None
        if self.worker:
            device = self.prefs.get("ocr_device")
            risk = self.prefs.get("risk_mode")
            options = self.worker.options
            self.worker.configure(replace(
                options,
                ocr_device=device if device in self._devices else options.ocr_device,
                risk_mode=risk if risk in RISK_PRESETS else options.risk_mode,
                keep_z=self.prefs.get("keep_z") is True,
                keep_s=self.prefs.get("keep_s") is True,
                final_bid_seconds=self.takeover.final_bid_seconds,
            ))

    @property
    def _devices(self):
        return {"cpu", *(gpu["spec"] for gpu in self.adapters)}

    def run(self):
        initial_position = {"x": 0, "y": 0} if self.saved_geometry else {}
        self.main = webview.create_window(
            "拍卖估值助手", str(self.ui / "index.html"),
            width=440, height=900, min_size=MIN_WINDOW_SIZE, frameless=True,
            easy_drag=False, on_top=bool(self.prefs.get("topmost", True)),
            **initial_position,
        )
        self.overlay = GameOverlay()
        self.main.events.before_show += self._restore_window
        self.main.events.moved += self._queue_geometry_save
        self.main.events.resized += self._queue_geometry_save
        self.main.events.closing += self._save_geometry_before_close
        self.main.events.closed += self._close
        self.main.expose(
            self.connect, self.detail, self.configure, self.set_topmost,
            self.set_overlay, self.set_takeover, self.set_takeover_final_bid_seconds,
            self.set_theme, self.window_info,
            self.drag_window, self.resize, self.minimize, self.close,
            self.set_retention, self.set_strategy,
        )
        try:
            webview.start(self._serve, gui="edgechromium")
        finally:
            self.closed.set()
            if self.worker:
                self.worker.stop()
            if self.scan_thread:
                self.scan_thread.join(timeout=2)

    def connect(self):
        ready = ready_payload(self.adapters, self.store, self.engine)
        ready["takeover_available"] = self.worker is not None
        ready["takeover"] = self.takeover.status()
        ready["prefs"]["takeover_final_bid_seconds"] = self.takeover.final_bid_seconds
        if self.worker:
            options = self.worker.options
            ready["prefs"].update(
                ocr_device=options.ocr_device,
                risk_mode=options.risk_mode, paused=options.paused,
                agent_mode=options.agent_mode,
                strategy_id=self.engine.strategy_id,
            )
        else:
            ready["prefs"]["strategy_id"] = self.engine.strategy_id
        events = [ready, self._history()]
        self.connected.set()
        return events

    def detail(self, match_id):
        return {"type": "detail", "id": match_id, "data": load_detail(self.store, match_id)}

    def configure(self, device, risk, paused):
        if not self.worker:
            return
        if device not in self._devices:
            return
        if risk not in RISK_PRESETS:
            return
        with self.settings_lock:
            if paused:
                self.takeover.enable(False)
            self.worker.configure(replace(
                self.worker.options, ocr_device=device,
                risk_mode=risk, paused=bool(paused),
            ))
            self.store.save_prefs(ocr_device=device, risk_mode=risk)

    def set_topmost(self, enabled):
        # Change Z order from the JS API thread without accessing WinForms controls.
        insert_after = -1 if enabled else -2
        user32.SetWindowPos(_hwnd(self.main), insert_after, 0, 0, 0, 0, 0x4013)
        self._save(topmost=bool(enabled))

    def set_overlay(self, enabled):
        self.overlay_enabled = bool(enabled)
        self._save(game_overlay=self.overlay_enabled)

    def set_retention(self, grade, enabled):
        if grade not in ("Z", "S"):
            return
        change = {f"keep_{grade.lower()}": bool(enabled)}
        with self.settings_lock:
            if self.worker:
                self.worker.configure(replace(self.worker.options, **change))
            self.store.save_prefs(**change)

    def set_strategy(self, strategy_id):
        if strategy_id not in self.engine.strategies:
            return None
        with self.settings_lock:
            profile = self.engine.set_strategy(strategy_id)
            self.store.save_prefs(strategy_id=profile.id)
        logger.info("切换估值策略：%s (%s)", profile.name, profile.id)
        return {
            "strategy_id": profile.id,
            "name": profile.name,
            "cell_ev": self.engine.get_cell_ev("mid"),
        }

    def set_takeover(self, enabled):
        return self._set_takeover(bool(enabled))

    def set_takeover_final_bid_seconds(self, seconds):
        with self.settings_lock:
            seconds = self.takeover.set_final_bid_seconds(seconds)
            if self.worker:
                self.worker.configure(replace(self.worker.options, final_bid_seconds=seconds))
            self.store.save_prefs(takeover_final_bid_seconds=seconds)
            return seconds

    def _set_takeover(self, enabled=None):
        with self.settings_lock:
            available = (
                self.worker and not self.worker.options.paused
                and not self.closing.is_set() and not self.closed.is_set()
            )
            if enabled is None:
                enabled = not self.takeover.status()["enabled"]
            status = self.takeover.enable(bool(available and enabled))
        if status["enabled"] and user32.GetForegroundWindow() == _hwnd(self.main):
            game_hwnd, _ = find_game_window()
            if client_rect(game_hwnd):
                user32.SetForegroundWindow(game_hwnd)
        return status

    def _listen_takeover_hotkey(self):
        if not user32.RegisterHotKey(None, TAKEOVER_HOTKEY_ID, MOD_NOREPEAT, VK_F4):
            logger.warning("无法注册全局 F4 热键 | Windows 错误=%d", ctypes.get_last_error())
            self._send({"type": "takeover_hotkey_unavailable"})
            return
        try:
            message = wt.MSG()
            while not self.closed.wait(0.015):
                while user32.PeekMessageW(ctypes.byref(message), None, WM_HOTKEY, WM_HOTKEY, 1):
                    if message.wParam == TAKEOVER_HOTKEY_ID:
                        self._set_takeover()
        finally:
            user32.UnregisterHotKey(None, TAKEOVER_HOTKEY_ID)

    def set_theme(self, theme):
        if theme in ("light", "dark"):
            self._save(theme=theme)

    def window_info(self):
        return {"python": sys.executable, "root": str(self.root)}

    def resize(self, edge):
        if edge in RESIZE_EDGES:
            self._drag(edge)

    def drag_window(self):
        self._drag("")

    def _drag(self, edge):
        hwnd = _hwnd(self.main)
        original = wt.RECT()
        anchor = wt.POINT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(original)):
            return
        user32.GetCursorPos(ctypes.byref(anchor))
        scale = (user32.GetDpiForWindow(hwnd) or 96) / 96
        min_width, min_height = (round(size * scale) for size in MIN_WINDOW_SIZE)
        cursor = wt.POINT()
        last_position = (anchor.x, anchor.y)
        # Frameless WinForms windows have no native resize frame. Work in physical pixels.
        while not self.closed.is_set() and user32.GetAsyncKeyState(0x01) & 0x8000:
            sleep(1 / 60)
            user32.GetCursorPos(ctypes.byref(cursor))
            if (cursor.x, cursor.y) == last_position:
                continue
            last_position = cursor.x, cursor.y
            dx, dy = cursor.x - anchor.x, cursor.y - anchor.y
            if not edge:
                user32.SetWindowPos(
                    hwnd, None, original.left + dx, original.top + dy, 0, 0, 0x0015
                )
                continue
            left, top, right, bottom = original.left, original.top, original.right, original.bottom
            if "w" in edge:
                left = min(left + dx, right - min_width)
            if "e" in edge:
                right = max(right + dx, left + min_width)
            if "n" in edge:
                top = min(top + dy, bottom - min_height)
            if "s" in edge:
                bottom = max(bottom + dy, top + min_height)
            user32.SetWindowPos(hwnd, None, left, top, right - left, bottom - top, 0x0014)

    def minimize(self):
        self._save_window_geometry()
        user32.ShowWindowAsync(_hwnd(self.main), 6)  # SW_MINIMIZE

    def _restore_window(self):
        if self.saved_geometry:
            _restore_geometry(_hwnd(self.main), self.saved_geometry)
        self.geometry_ready = True

    def _queue_geometry_save(self, *_):
        with self.geometry_lock:
            if not self.geometry_ready:
                return
            self.geometry_changed_at = monotonic()
            if self.geometry_timer is None:
                self._schedule_geometry_save(GEOMETRY_SAVE_DELAY)

    def _schedule_geometry_save(self, delay):
        self.geometry_timer = Timer(delay, self._save_geometry_when_idle)
        self.geometry_timer.daemon = True
        self.geometry_timer.start()

    def _save_geometry_when_idle(self):
        with self.geometry_lock:
            self.geometry_timer = None
            if not self.geometry_ready:
                return
            remaining = GEOMETRY_SAVE_DELAY - (monotonic() - self.geometry_changed_at)
            if remaining > 0:
                self._schedule_geometry_save(remaining)
                return
        self._save_window_geometry()

    def _save_window_geometry(self):
        with self.geometry_lock:
            if not self.geometry_ready:
                return
            hwnd = _hwnd(self.main)
            rect = wt.RECT()
            if user32.IsIconic(hwnd) or user32.IsZoomed(hwnd) or not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return
            geometry = dict(
                x=rect.left, y=rect.top, width=rect.right - rect.left,
                height=rect.bottom - rect.top,
            )
            if geometry != self.saved_geometry:
                self._save(window_geometry=geometry)
                self.saved_geometry = geometry

    def _save_geometry_before_close(self):
        self._save_window_geometry()
        with self.geometry_lock:
            self.geometry_ready = False
            if self.geometry_timer:
                self.geometry_timer.cancel()

    def close(self):
        if self.closing.is_set():
            return
        self.closing.set()
        self.takeover.enable(False)
        hwnd = _hwnd(self.main)
        # Let pywebview deliver the JS API reply before destroying WebView2.
        timer = Timer(0.2, user32.PostMessageW, args=(hwnd, 0x0010, 0, 0))
        timer.daemon = True
        timer.start()

    def _close(self):
        self.closed.set()
        self.takeover.enable(False)
        if self.worker:
            self.worker.stop()

    def _save(self, **prefs):
        with self.settings_lock:
            self.store.save_prefs(**prefs)

    def _history(self):
        return {"type": "history", "rows": load_history(self.store)}

    def _send(self, event):
        if not self.closing.is_set() and not self.closed.is_set():
            self.main.run_js(f"window.auctionReceive({json.dumps(event)})")

    def _serve(self):
        while not self.closed.is_set() and not self.connected.wait(0.1):
            pass
        if self.closed.is_set():
            return
        try:
            if self.worker:
                self._scan()
            else:
                self._replay()
        except Exception as error:
            if not self.closed.is_set():
                self._send({"type": "takeover", **self.takeover.enable(False)})
                logger.exception("桌面界面后台任务异常")
                self._send({"type": "error", "message": str(error)})

    def _scan(self):
        Thread(target=self._listen_takeover_hotkey, name="takeover-hotkey", daemon=True).start()
        self.scan_thread = Thread(target=self.worker.run, name="auction-scan", daemon=True)
        self.scan_thread.start()
        try:
            shown_revision = 0
            queued_event = None
            while not self.closed.is_set():
                if queued_event is None:
                    try:
                        event = self.worker.events.get(timeout=0.1)
                    except Empty:
                        event = None
                else:
                    event, queued_event = queued_event, None
                if isinstance(event, ScanUpdate):
                    # Prefer the latest captured frame if publishing or clicking fell behind.
                    if event.captured_at:
                        for _ in range(16):
                            try:
                                newest = self.worker.events.get_nowait()
                            except Empty:
                                break
                            if not isinstance(newest, ScanUpdate) or not newest.captured_at:
                                queued_event = newest
                                break
                            event = newest
                    payload = update_payload(event)
                    options = self.worker.options
                    current = event.retention is None or event.retention == (options.keep_z, options.keep_s)
                    current = current and (
                        event.final_bid_seconds is None or event.final_bid_seconds == options.final_bid_seconds
                    )
                    if current and not options.paused and not self.closing.is_set():
                        payload["takeover_detail"] = self.takeover.process(event)
                    self.overlay.update(event.game_rect, event.action_hints if current else ())
                    if current:
                        self._send(payload)
                elif isinstance(event, OcrStatus):
                    self._send({"type": "ocr_status", "backend": event.backend})
                elif isinstance(event, MatchSaved):
                    self._send(self._history())
                status = self.takeover.status()
                if shown_revision != status["revision"]:
                    shown_revision = status["revision"]
                    self._send({"type": "takeover", **status})
                self.overlay.refresh(
                    self.overlay_enabled and not self.worker.options.paused and not self.closing.is_set(),
                    _hwnd(self.main),
                )
        finally:
            self.overlay.close()


    def _replay(self):
        latest = next(reversed(list(self.store.iter_matches())), None)
        if latest is None:
            self._send({"type": "error", "message": "没有可回放的对局记录"})
            return
        match_id, record = latest
        self._send(self.detail(match_id))
        event = replay_update(record)
        while not self.closed.is_set():
            self._send(event)
            self.closed.wait(1.2)

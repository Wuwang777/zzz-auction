"""Execute the current primary recommendation on a foreground game window."""

import ctypes
import ctypes.wintypes as wt
import logging
from dataclasses import replace
from threading import Lock
from time import monotonic

import numpy as np
from mss.exception import ScreenShotError
from PIL import Image

from .. import confirmation
from ..contracts import screen_hint_rect
from ..conversion import action_matches
from ..windows import WindowsCapture, client_rect, is_game_foreground


logger = logging.getLogger(__name__)
MAX_FRAME_AGE = 1.25
MAX_RECHECK_AGE = 4.0
PATCH_SIZE = (56, 20)
MIN_CLICK_INTERVAL = 0.6
VK_F4 = 0x73

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.WindowFromPoint.argtypes = (wt.POINT,)
user32.WindowFromPoint.restype = wt.HWND
user32.GetAncestor.argtypes = (wt.HWND, wt.UINT)
user32.GetAncestor.restype = wt.HWND


class MouseInput(ctypes.Structure):
    _fields_ = (
        ("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t),
    )


class Input(ctypes.Structure):
    # MouseInput is the largest member of the Win32 INPUT union.
    _fields_ = (("type", wt.DWORD), ("mouse", MouseInput))


user32.SendInput.argtypes = (wt.UINT, ctypes.POINTER(Input), ctypes.c_int)
user32.SendInput.restype = wt.UINT


def _f4_pressed():
    return bool(user32.GetAsyncKeyState(VK_F4) & 0x8000)


def _target_point(bounds, hint):
    x1, y1, x2, y2 = screen_hint_rect(bounds, hint)
    return wt.POINT(round((x1 + x2) / 2), round((y1 + y2) / 2))


def capture_action_patches(image, bounds, hint):
    width, height = image.size
    left, top = bounds["left"], bounds["top"]
    x1, y1, x2, y2 = screen_hint_rect(bounds, hint)
    inset_x = (x2 - x1) * 0.12
    inset_y = (y2 - y1) * 0.12
    # Keep the stage header and selected button. The center timer changes every second.
    areas = (
        (0.08 * width, 0.03 * height, 0.43 * width, 0.10 * height),
        (0.57 * width, 0.03 * height, 0.88 * width, 0.10 * height),
        (x1 - left + inset_x, y1 - top + inset_y, x2 - left - inset_x, y2 - top - inset_y),
    )
    if regions := confirmation.recheck_regions(hint.key):
        areas = []
        for region in regions:
            a, b, c, d = screen_hint_rect(bounds, replace(hint, rect=region))
            areas.append((a - left, b - top, c - left, d - top))
    elif hint.key == "final_min_bid":
        areas += ((0.75 * width, 0.23 * height, 0.91 * width, 0.60 * height),)
    elif hint.key.startswith("bid_slot_"):
        areas += ((x1 - left - 0.09 * width, y1 - top, x1 - left, y2 - top),)
    return tuple(
        image.crop(tuple(round(value) for value in area))
        .resize(PATCH_SIZE, Image.Resampling.BILINEAR).tobytes()
        for area in areas
    )


def _capture_current(rect):
    bounds = client_rect(rect["hwnd"])
    if not bounds or any(rect[key] != value for key, value in bounds.items()) or not is_game_foreground(rect):
        return None
    with WindowsCapture() as capture:
        image, _ = capture.grab(bounds)
    return image


def _same_screen(rect, hint, expected):
    if not expected or (image := _capture_current(rect)) is None:
        return False
    current = capture_action_patches(image, rect, hint)
    for index, (before, after) in enumerate(zip(expected, current, strict=True)):
        old_pixels = np.frombuffer(before, dtype=np.uint8).astype(np.int16)
        new_pixels = np.frombuffer(after, dtype=np.uint8)
        delta = np.abs(old_pixels - new_pixels).reshape(-1, 3)
        changed_fraction = 0.01 if index == 3 else 0.08
        if delta.mean() > 6 or (delta.max(axis=1) > 30).mean() > changed_fraction:
            return False
    return True


def _click(rect, hint):
    hwnd = rect["hwnd"]
    bounds = client_rect(hwnd)
    if not bounds or any(rect[key] != value for key, value in bounds.items()):
        return "游戏窗口位置已变化，等待重新识别"
    point = _target_point(bounds, hint)
    if user32.GetAncestor(user32.WindowFromPoint(point), 2) != hwnd:
        return "目标按钮被其他窗口挡住"
    if (
        not is_game_foreground(rect) or _f4_pressed()
        or user32.GetAsyncKeyState(0x01) & 0x8000
        or not user32.SetCursorPos(point.x, point.y)
    ):
        return "鼠标暂不可用，请确认游戏在前台并松开左键"
    if not is_game_foreground(rect) or _f4_pressed():
        return "已停止或游戏窗口已离开前台"
    events = (Input * 2)(Input(0, MouseInput(dwFlags=0x02)), Input(0, MouseInput(dwFlags=0x04)))
    count = user32.SendInput(2, events, ctypes.sizeof(Input))
    if count == 1:
        user32.SendInput(1, ctypes.byref(events[1]), ctypes.sizeof(Input))
    if not count:
        logger.warning("Windows 未接受自动接管的鼠标点击")
        return "Windows 未接受鼠标点击"
    return True


class Takeover:
    def __init__(self):
        self.lock = Lock()
        self.enabled = False
        self.revision = 0
        self.armed_at = 0.0
        self.last_click = 0.0
        self.context = None
        self.clicked = {}
        self.confirmed_popup = None

    def enable(self, enabled):
        with self.lock:
            enabled = bool(enabled)
            if enabled and not self.enabled:
                self.armed_at = monotonic()
            if enabled != self.enabled:
                self.revision += 1
            self.enabled = enabled
            return {"enabled": self.enabled, "revision": self.revision}

    def status(self):
        with self.lock:
            return {"enabled": self.enabled, "revision": self.revision}

    def process(self, update):
        popup = update.stage == confirmation.STAGE
        if not popup:
            self.confirmed_popup = None
        if not self.enabled:
            return None
        rect = update.game_rect
        if not rect or "hwnd" not in rect or update.stage in ("other", "idle"):
            return "等待识别到拍卖画面"
        context = (rect["hwnd"], update.match_id, update.round_num, update.stage)
        # A confirmation can temporarily cover the same bid screen.
        if not popup and self.context != context:
            self.context = context
            self.clicked.clear()
        hint = next((h for h in update.action_hints if not h.secondary), None)
        if not hint:
            return "等待可执行的建议"
        conversion = hint.key.startswith("conversion_")
        if conversion and not any(update.retention or ()):
            return "请确认保留结果后，手动点击「下一步」"
        if not update.captured_in_foreground or not is_game_foreground(rect):
            return "请将游戏窗口切到前台"
        key = "buy_slot" if hint.key.startswith("buy_slot_") else hint.key
        popup_id = (rect["hwnd"], update.match_id, key)
        bid = update.action_bid
        now = monotonic()
        age = now - update.captured_at
        if (popup and popup_id == self.confirmed_popup) or (not popup and bid <= self.clicked.get(key, -1)):
            return "已点击，等待推荐变化"
        if update.captured_at <= self.armed_at or now - self.last_click < MIN_CLICK_INTERVAL:
            return "等待下一帧识别"
        if update.stage == "final_bid" and (update.timer is None or update.timer <= age):
            return "当前出价窗口已结束，等待新建议"
        if age > MAX_RECHECK_AGE:
            return "识别耗时过长，等待新画面"
        try:
            if conversion:
                image = _capture_current(rect)
                if image is None or not action_matches(image, update.retention, hint.key):
                    return "藏品选择或按钮状态已变化，等待重新识别"
            elif popup or age > MAX_FRAME_AGE:
                if not _same_screen(rect, hint, update.action_patches):
                    return "画面或按钮已变化，等待重新识别"
        except (OSError, ScreenShotError):
            logger.debug("无法复核自动接管画面", exc_info=True)
            return "暂时无法复核游戏画面"
        with self.lock:
            now = monotonic()
            age = now - update.captured_at
            if not self.enabled or update.captured_at <= self.armed_at:
                return None
            if age > MAX_RECHECK_AGE or (update.stage == "final_bid" and update.timer <= age):
                return "建议已过期，等待重新识别"
            result = _click(rect, hint)
            if result is True:
                self.last_click = now
                if popup:
                    self.confirmed_popup = popup_id
                else:
                    self.clicked[key] = bid
                logger.info("自动接管 | 阶段=%s 动作=%s", update.stage, hint.key)
                return f"已点击：{hint.label}"
            return result

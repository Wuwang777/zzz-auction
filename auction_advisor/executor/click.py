"""Execute the current primary recommendation on a foreground game window."""

import ctypes
import ctypes.wintypes as wt
import logging
import math
import random
from dataclasses import replace
from threading import Lock
from time import monotonic, sleep

import numpy as np
from mss.exception import ScreenShotError
from PIL import Image

from .. import confirmation
from ..contracts import screen_hint_rect
from ..conversion import action_matches
from ..settings import FINAL_BID_SNIPE_SECONDS
from ..windows import WindowsCapture, client_rect, is_game_foreground


logger = logging.getLogger(__name__)
MAX_FRAME_AGE = 1.25
MAX_RECHECK_AGE = 4.0
PATCH_SIZE = (56, 20)
MIN_CLICK_INTERVAL = 0.6
LOBBY_MATCH_RETRY_SECONDS = 60.0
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


def _jittered_target_point(bounds, hint, rng=None):
    """在目标按钮中心附近加入轻微随机偏移，避免每次点击完全重合在同一像素。"""
    x1, y1, x2, y2 = screen_hint_rect(bounds, hint)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rx = max(0.0, (x2 - x1) * 0.14)
    ry = max(0.0, (y2 - y1) * 0.14)
    gen = rng or random
    return wt.POINT(
        round(cx + gen.uniform(-rx, rx)),
        round(cy + gen.uniform(-ry, ry)),
    )


def _bezier_path(start, end, *, steps=None, rng=None):
    """生成从 start 到 end 的三阶贝塞尔拟真鼠标轨迹（缓入缓出）。"""
    x0, y0 = float(start[0]), float(start[1])
    x3, y3 = float(end[0]), float(end[1])
    dx, dy = x3 - x0, y3 - y0
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return [(round(x3), round(y3))]

    gen = rng or random
    if steps is None:
        steps = max(10, min(28, int(round(dist / 28.0)) + 8))

    # 垂直于起点→终点的单位法向量，用于构造自然弧度控制点
    nx, ny = -dy / dist, dx / dist
    arc = min(dist * 0.25, 110.0)
    side = gen.choice((-1.0, 1.0))
    offset1 = side * gen.uniform(0.25, 0.9) * arc
    offset2 = side * gen.uniform(0.15, 0.7) * arc

    t1 = gen.uniform(0.22, 0.38)
    t2 = gen.uniform(0.62, 0.80)
    x1 = x0 + dx * t1 + nx * offset1
    y1 = y0 + dy * t1 + ny * offset1
    x2 = x0 + dx * t2 + nx * offset2
    y2 = y0 + dy * t2 + ny * offset2

    points = []
    for i in range(1, steps + 1):
        u = i / steps
        # smoothstep 缓入缓出：起手加速，接近目标时减速
        t = u * u * (3.0 - 2.0 * u)
        mt = 1.0 - t
        px = mt * mt * mt * x0 + 3.0 * mt * mt * t * x1 + 3.0 * mt * t * t * x2 + t * t * t * x3
        py = mt * mt * mt * y0 + 3.0 * mt * mt * t * y1 + 3.0 * mt * t * t * y2 + t * t * t * y3
        if i < steps:
            px += gen.uniform(-0.8, 0.8)
            py += gen.uniform(-0.8, 0.8)
        else:
            px, py = x3, y3
        points.append((round(px), round(py)))
    return points


def _move_cursor_bezier(rect, target, *, rng=None):
    """沿三阶贝塞尔曲线平滑移动鼠标至目标点；若窗口离开前台或触发 F4 立即中止。"""
    cur = wt.POINT()
    if not user32.GetCursorPos(ctypes.byref(cur)):
        return bool(user32.SetCursorPos(target.x, target.y))
    start = (cur.x, cur.y)
    end = (target.x, target.y)
    dist = math.hypot(end[0] - start[0], end[1] - start[1])
    path = _bezier_path(start, end, rng=rng)
    gen = rng or random
    total_duration = min(0.16, max(0.035, dist / 3200.0 + gen.uniform(0.015, 0.035)))
    step_delay = total_duration / max(1, len(path))
    for px, py in path:
        if (
            not is_game_foreground(rect)
            or _f4_pressed()
            or user32.GetAsyncKeyState(0x01) & 0x8000
        ):
            return False
        if not user32.SetCursorPos(px, py):
            return False
        sleep(step_delay * gen.uniform(0.7, 1.3))
    return True


def _settlement_value_patch(image):
    # The settlement OCR reads the box value in the left column of this panel.
    width, height = image.size
    x0, y0, x1, y1 = 260, 300, 560, 375
    return image.crop((round(x0 * width / 1280), round(y0 * height / 720),
                       round(x1 * width / 1280), round(y1 * height / 720))).tobytes()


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
    patches = tuple(
        image.crop(tuple(round(value) for value in area))
        .resize(PATCH_SIZE, Image.Resampling.BILINEAR).tobytes()
        for area in areas
    )
    if hint.key == "settle_next":
        patches += (_settlement_value_patch(image),)
    return patches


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
    if len(expected) != len(current):
        return False
    if hint.key == "settle_next":
        if expected[-1] != current[-1]:
            return False
        expected, current = expected[:-1], current[:-1]
    for index, (before, after) in enumerate(zip(expected, current, strict=True)):
        old_pixels = np.frombuffer(before, dtype=np.uint8).astype(np.int16)
        new_pixels = np.frombuffer(after, dtype=np.uint8)
        delta = np.abs(old_pixels - new_pixels).reshape(-1, 3)
        changed_fraction = 0.01 if index == 3 else 0.08
        if delta.mean() > 6 or (delta.max(axis=1) > 30).mean() > changed_fraction:
            return False
    return True


def _same_settlement_value(rect, expected):
    try:
        image = _capture_current(rect)
    except (OSError, ScreenShotError):
        return False
    return image is not None and _settlement_value_patch(image) == expected


def _click(rect, hint, *, verify=None, deadline=None):
    hwnd = rect["hwnd"]
    bounds = client_rect(hwnd)
    if not bounds or any(rect[key] != value for key, value in bounds.items()):
        return "游戏窗口位置已变化，等待重新识别"
    point = _jittered_target_point(bounds, hint)
    if user32.GetAncestor(user32.WindowFromPoint(point), 2) != hwnd:
        return "目标按钮被其他窗口挡住"
    if (
        not is_game_foreground(rect) or _f4_pressed()
        or user32.GetAsyncKeyState(0x01) & 0x8000
        or not _move_cursor_bezier(rect, point)
    ):
        return "鼠标暂不可用，请确认游戏在前台并松开左键"
    if not is_game_foreground(rect) or _f4_pressed():
        return "已停止或游戏窗口已离开前台"
    sleep(random.uniform(0.012, 0.032))
    if verify is not None and not verify():
        return "结算估值画面已变化，等待重新识别"
    if deadline is not None and monotonic() >= deadline:
        return "当前出价窗口已结束，等待新建议"
    events = (Input * 2)(Input(0, MouseInput(dwFlags=0x02)), Input(0, MouseInput(dwFlags=0x04)))
    count = user32.SendInput(2, events, ctypes.sizeof(Input))
    if count == 1:
        user32.SendInput(1, ctypes.byref(events[1]), ctypes.sizeof(Input))
    if not count:
        logger.warning("Windows 未接受自动接管的鼠标点击")
        return "Windows 未接受鼠标点击"
    return True


class Takeover:
    def __init__(self, final_bid_seconds=FINAL_BID_SNIPE_SECONDS):
        self.lock = Lock()
        self.final_bid_seconds = FINAL_BID_SNIPE_SECONDS
        self.set_final_bid_seconds(final_bid_seconds)
        self.enabled = False
        self.revision = 0
        self.armed_at = 0.0
        self.last_click = 0.0
        self.context = None
        self.clicked = {}
        self.lobby_match_retry_at = 0.0
        self.confirmed_popup = None

    def set_final_bid_seconds(self, seconds):
        with self.lock:
            if type(seconds) is int and 1 <= seconds <= FINAL_BID_SNIPE_SECONDS:
                self.final_bid_seconds = seconds
            return self.final_bid_seconds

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
            self.lobby_match_retry_at = 0.0
        hint = next((h for h in update.action_hints if not h.secondary), None)
        if not hint:
            return "等待可执行的建议"
        settle_next = hint.key == "settle_next"
        buy_continue = update.stage == "buy" and hint.key == "continue_btn"
        if buy_continue:
            if update.buy_continue_reason not in ("purchased", "skip"):
                return "等待核对购买线索"
            if "buy_slot" in self.clicked and (
                update.buy_continue_reason != "purchased" or update.captured_at <= self.last_click
            ):
                return "已点击购买，等待游戏确认已购"
        if settle_next and (update.stage != "settle" or not update.settle_can_continue):
            return "等待结算估值连续 3 秒不变"
        conversion = hint.key.startswith("conversion_")
        if not update.captured_in_foreground or not is_game_foreground(rect):
            return "请将游戏窗口切到前台"
        key = "buy_slot" if hint.key.startswith("buy_slot_") else hint.key
        popup_id = (rect["hwnd"], update.match_id, key)
        bid = update.action_bid
        now = monotonic()
        age = now - update.captured_at
        retry_match = update.stage == "lobby" and key == "lobby_match" and key in self.clicked
        if retry_match:
            # 只接受超时后采集的新帧。Windows 收到点击不代表游戏已开始排队。
            if update.captured_at < self.lobby_match_retry_at:
                return "已点击匹配，等待进入匹配队列"
            if not update.lobby_match_visible:
                return "匹配超时，等待识别到右下角匹配按钮"
        elif (popup and popup_id == self.confirmed_popup) or (not popup and bid <= self.clicked.get(key, -1)):
            return "已点击，等待推荐变化"
        if update.captured_at <= self.armed_at or now - self.last_click < MIN_CLICK_INTERVAL:
            return "等待下一帧识别"
        deadline = None
        if update.stage == "final_bid":
            if update.timer is None or update.timer <= age:
                return "当前出价窗口已结束，等待新建议"
            deadline = update.captured_at + update.timer
        if age > MAX_RECHECK_AGE:
            return "识别耗时过长，等待新画面"
        try:
            if conversion:
                if update.retention is None:
                    return "等待确认藏品保留设置"
                image = _capture_current(rect)
                if image is None or not action_matches(image, update.retention, hint.key):
                    return "藏品选择或按钮状态已变化，等待重新识别"
            elif retry_match or popup or settle_next or buy_continue or age > MAX_FRAME_AGE:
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
            if age > MAX_RECHECK_AGE or (deadline is not None and now >= deadline):
                return "建议已过期，等待重新识别"
            if deadline is not None:
                if deadline - now > self.final_bid_seconds:
                    return f"等待剩余 {self.final_bid_seconds} 秒再自动出价"
                result = _click(rect, hint, deadline=deadline)
            elif settle_next:
                result = _click(rect, hint, verify=lambda: _same_settlement_value(rect, update.action_patches[-1]))
            else:
                result = _click(rect, hint)
            if result is True:
                self.last_click = now
                if popup:
                    self.confirmed_popup = popup_id
                else:
                    self.clicked[key] = bid
                    if key == "lobby_match":
                        self.lobby_match_retry_at = monotonic() + LOBBY_MATCH_RETRY_SECONDS
                        if retry_match:
                            logger.warning(
                                "自动接管 | 大厅匹配超时，已重试 lobby_match | 间隔下限=%gs",
                                LOBBY_MATCH_RETRY_SECONDS,
                            )
                logger.info("自动接管 | 阶段=%s 动作=%s", update.stage, hint.key)
                return f"已点击：{hint.label}"
            return result

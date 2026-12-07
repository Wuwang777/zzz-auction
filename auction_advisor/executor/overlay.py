"""Draw game hints in small, borderless Win32 layered windows."""

import ctypes
import ctypes.wintypes as wt
from functools import lru_cache
import logging
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

from ..contracts import screen_hint_rect
from ..windows import client_rect


logger = logging.getLogger(__name__)
user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)


class BitmapHeader(ctypes.Structure):
    _fields_ = [
        ("size", wt.DWORD), ("width", wt.LONG), ("height", wt.LONG),
        ("planes", wt.WORD), ("bit_count", wt.WORD), ("compression", wt.DWORD),
        ("image_size", wt.DWORD), ("x_density", wt.LONG), ("y_density", wt.LONG),
        ("colors_used", wt.DWORD), ("important_colors", wt.DWORD),
    ]


class Blend(ctypes.Structure):
    _fields_ = [(name, wt.BYTE) for name in ("operation", "flags", "opacity", "alpha_format")]


def _bind(library, name, result, *args):
    function = getattr(library, name)
    function.argtypes = args
    function.restype = result
    return function


create_window = _bind(
    user32, "CreateWindowExW", wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR,
    wt.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wt.HWND, wt.HMENU, wt.HINSTANCE, ctypes.c_void_p,
)
show_window = _bind(user32, "ShowWindow", wt.BOOL, wt.HWND, ctypes.c_int)
destroy_window = _bind(user32, "DestroyWindow", wt.BOOL, wt.HWND)
set_capture_affinity = _bind(user32, "SetWindowDisplayAffinity", wt.BOOL, wt.HWND, wt.DWORD)
foreground_window = _bind(user32, "GetForegroundWindow", wt.HWND)
window_visible = _bind(user32, "IsWindowVisible", wt.BOOL, wt.HWND)
window_dpi = _bind(user32, "GetDpiForWindow", wt.UINT, wt.HWND)
get_dc = _bind(user32, "GetDC", wt.HDC, wt.HWND)
release_dc = _bind(user32, "ReleaseDC", ctypes.c_int, wt.HWND, wt.HDC)
update_layer = _bind(
    user32, "UpdateLayeredWindow", wt.BOOL, wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT),
    ctypes.POINTER(wt.SIZE), wt.HDC, ctypes.POINTER(wt.POINT), wt.COLORREF,
    ctypes.POINTER(Blend), wt.DWORD,
)
peek_message = _bind(user32, "PeekMessageW", wt.BOOL, ctypes.POINTER(wt.MSG), wt.HWND,
                     wt.UINT, wt.UINT, wt.UINT)
dispatch_message = _bind(user32, "DispatchMessageW", wt.LPARAM, ctypes.POINTER(wt.MSG))
create_dc = _bind(gdi32, "CreateCompatibleDC", wt.HDC, wt.HDC)
delete_dc = _bind(gdi32, "DeleteDC", wt.BOOL, wt.HDC)
create_bitmap = _bind(
    gdi32, "CreateDIBSection", wt.HBITMAP, wt.HDC, ctypes.POINTER(BitmapHeader),
    wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD,
)
select_object = _bind(gdi32, "SelectObject", wt.HGDIOBJ, wt.HDC, wt.HGDIOBJ)
delete_object = _bind(gdi32, "DeleteObject", wt.BOOL, wt.HGDIOBJ)

WS_POPUP = 0x80000000
HINT_WINDOW_STYLE = (
    0x00000008  # WS_EX_TOPMOST
    | 0x00000020  # WS_EX_TRANSPARENT
    | 0x00000080  # WS_EX_TOOLWINDOW
    | 0x00080000  # WS_EX_LAYERED
    | 0x08000000  # WS_EX_NOACTIVATE
)


@lru_cache(maxsize=8)
def _label_font(size):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for filename in ("msyhbd.ttc", "msyh.ttc", "segoeui.ttf"):
        try:
            return ImageFont.truetype(str(fonts / filename), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _render_hint(bounds, hint, scale):
    x1, y1, x2, y2 = map(round, screen_hint_rect(bounds, hint))
    width, height = max(1, x2 - x1), max(1, y2 - y1)
    padding = max(3, round(8 * scale))
    radius = max(2, round(6 * scale))
    border = max(1, round((2 if hint.secondary else 3) * scale))
    label = hint.label if not hint.secondary else ""
    label_width = label_height = label_gap = 0
    if label:
        font = _label_font(max(10, round(12 * scale)))
        text_x1, text_y1, text_x2, text_y2 = font.getbbox(label)
        label_width = text_x2 - text_x1 + round(20 * scale)
        label_height = max(text_y2 - text_y1 + 6, round(22 * scale))
        label_gap = round(5 * scale)

    inner_width = max(width, label_width)
    size = (inner_width + 2 * padding, height + label_height + label_gap + 2 * padding)
    frame_x = padding + (inner_width - width) // 2
    frame_y = padding + label_height + label_gap
    frame = (frame_x, frame_y, frame_x + width - 1, frame_y + height - 1)
    color = ImageColor.getrgb(hint.color)
    glow_mask = Image.new("L", size)
    ImageDraw.Draw(glow_mask).rounded_rectangle(frame, radius, outline=115, width=border + 2)
    image = Image.new("RGBA", size, color)
    image.putalpha(glow_mask.filter(ImageFilter.GaussianBlur(padding / 3)))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(frame, radius, outline=(*color, 205 if hint.secondary else 255), width=border)
    if label:
        left = padding + (inner_width - label_width) // 2
        draw.rounded_rectangle(
            (left, padding, left + label_width - 1, padding + label_height - 1),
            radius, fill=(18, 21, 28, 250), outline=color, width=max(1, round(scale)),
        )
        text_top = padding + (label_height - (text_y2 - text_y1)) // 2
        draw.text((left + round(10 * scale) - text_x1, text_top - text_y1), label, "white", font)
    return (x1 - frame_x, y1 - frame_y), image


def _present(hwnd, position, image):
    width, height = image.size
    rgba = np.asarray(image, dtype=np.uint16)
    pixels = rgba[:, :, [2, 1, 0, 3]].copy()
    pixels[:, :, :3] = (pixels[:, :, :3] * rgba[:, :, 3:] + 127) // 255
    screen = get_dc(None)
    memory = bitmap = original = None
    try:
        if not screen or not (memory := create_dc(screen)):
            raise ctypes.WinError(ctypes.get_last_error())
        header = BitmapHeader(ctypes.sizeof(BitmapHeader), width, -height, 1, 32)
        bits = ctypes.c_void_p()
        bitmap = create_bitmap(screen, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
        if not bitmap or not bits:
            raise ctypes.WinError(ctypes.get_last_error())
        original = select_object(memory, bitmap)
        if not original:
            raise ctypes.WinError(ctypes.get_last_error())
        ctypes.memmove(bits, pixels.astype(np.uint8).tobytes(), width * height * 4)
        if not update_layer(
            hwnd, screen, ctypes.byref(wt.POINT(*position)), ctypes.byref(wt.SIZE(width, height)),
            memory, ctypes.byref(wt.POINT()), 0, ctypes.byref(Blend(0, 0, 255, 1)), 2,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        if original:
            select_object(memory, original)
        if bitmap:
            delete_object(bitmap)
        if memory:
            delete_dc(memory)
        if screen:
            release_dc(None, screen)


class GameOverlay:
    def __init__(self):
        self.rect = None
        self.hints = ()
        self.windows = []
        self.frame = None

    def update(self, rect, hints):
        self.rect = rect
        self.hints = hints

    def refresh(self, enabled, assistant_hwnd):
        if self.windows:
            message = wt.MSG()
            while peek_message(ctypes.byref(message), None, 0, 0, 1):  # PM_REMOVE
                dispatch_message(ctypes.byref(message))
        game_hwnd = self.rect and self.rect.get("hwnd")
        bounds = None
        if (
            enabled and self.hints and game_hwnd and window_visible(game_hwnd)
            and foreground_window() in (game_hwnd, assistant_hwnd)
        ):
            bounds = client_rect(game_hwnd)
        if not bounds:
            if self.frame is not None:
                self._hide()
                self.frame = None
            return

        scale = (window_dpi(game_hwnd) or 96) / 96
        frame = (bounds, self.hints, scale)
        if frame == self.frame:
            return
        self.frame = frame
        try:
            while len(self.windows) < len(self.hints):
                hwnd = create_window(
                    HINT_WINDOW_STYLE, "Static", None, WS_POPUP, 0, 0, 1, 1,
                    None, None, None, None,
                )
                if not hwnd:
                    raise ctypes.WinError(ctypes.get_last_error())
                self.windows.append(hwnd)
                if not set_capture_affinity(hwnd, 0x11):
                    logger.warning("无法从屏幕捕获中排除游戏提示窗口")
            for hwnd, hint in zip(self.windows, self.hints):
                _present(hwnd, *_render_hint(bounds, hint, scale))
                show_window(hwnd, 4)  # SW_SHOWNOACTIVATE
            for hwnd in self.windows[len(self.hints):]:
                show_window(hwnd, 0)
        except OSError:
            self._hide()
            logger.exception("无法显示游戏提示窗口")

    def _hide(self):
        for hwnd in self.windows:
            show_window(hwnd, 0)

    def close(self):
        for hwnd in self.windows:
            destroy_window(hwnd)
        self.windows.clear()
        self.frame = None

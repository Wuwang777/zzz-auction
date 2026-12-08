"""视觉层的像素缓存与命中统计。"""

from __future__ import annotations

import copy as _copy
import hashlib
from collections import OrderedDict

import numpy as np

_MISS = object()

# 棋盘判定真正读到的区域：外框高光(162..718, 157..642) 覆盖棋盘盒、
# 聊天贴纸条(633..641) 与左侧白色边框；超出的像素不参与计算。
BOARD_CACHE_BOX = (162, 157, 718, 642)


def _digest(array: np.ndarray) -> bytes:
    buf = array if array.flags.c_contiguous else np.ascontiguousarray(array)
    return hashlib.blake2b(buf, digest_size=16).digest()


def copy_board(board):
    """Fast exact structural copy of a parse_board() result dict (or None)."""
    if board is None:
        return None
    if not isinstance(board, dict):
        return _copy.deepcopy(board)
    out = dict(board)
    items = board.get("items")
    if items is not None:
        copied_items = []
        for it in items:
            if isinstance(it, dict):
                cit = dict(it)
                fs = cit.get("feasible_shapes")
                if isinstance(fs, list):
                    cit["feasible_shapes"] = list(fs)
                copied_items.append(cit)
            else:
                copied_items.append(_copy.deepcopy(it))
        out["items"] = copied_items
    dark_cells = board.get("dark_cells")
    if dark_cells is not None:
        out["dark_cells"] = [list(rc) for rc in dark_cells]
    return out


class VisionCache:
    """按像素摘要复用上一帧结果。"""

    def __init__(self, ocr_capacity: int = 300):
        self.ocr_capacity = ocr_capacity
        self._ocr: OrderedDict = OrderedDict()
        self._ocr_engine = None
        self.header_anchor = None
        self._artwork: OrderedDict = OrderedDict()
        self._board_key = None
        self._board_value = None
        self.stats = {
            "board_hit": 0,
            "board_miss": 0,
            "ocr_hit": 0,
            "ocr_miss": 0,
            "timer_fast": 0,
            "art_hit": 0,
            "art_miss": 0,
        }

    # ---------------------------------------------------------------- 棋盘
    def board_get(self, key):
        if self._board_key == key:
            self.stats["board_hit"] += 1
            return self._board_value
        self.stats["board_miss"] += 1
        return _MISS

    def board_put(self, key, value):
        self._board_key = key
        # 存副本：调用方拿到的对象还会被下游改写
        self._board_value = copy_board(value)

    def board_key(self, rgb: np.ndarray, original, artwork_box) -> tuple:
        x0, y0, x1, y1 = BOARD_CACHE_BOX
        region = rgb[y0:y1, x0:x1]
        source = None
        if original.size != (rgb.shape[1], rgb.shape[0]):
            ax0, ay0, ax1, ay1 = artwork_box
            sx = original.width / rgb.shape[1]
            sy = original.height / rgb.shape[0]
            patch = original.crop((ax0 * sx, ay0 * sy, ax1 * sx, ay1 * sy))
            source = hashlib.blake2b(patch.tobytes(), digest_size=16).digest()
        return (_digest(region), rgb.shape, original.size, original.mode, source)

    def art_get(self, key):
        result = self._artwork.get(key, _MISS)
        if result is _MISS:
            self.stats["art_miss"] += 1
        else:
            self.stats["art_hit"] += 1
            self._artwork.move_to_end(key)
        return result

    def art_put(self, key, value):
        self._artwork[key] = value
        if len(self._artwork) > 512:
            self._artwork.popitem(last=False)

    # ---------------------------------------------------------------- OCR
    def ocr_get(self, key):
        value = self._ocr.get(key, _MISS)
        if value is _MISS:
            self.stats["ocr_miss"] += 1
            return _MISS
        self.stats["ocr_hit"] += 1
        self._ocr.move_to_end(key)
        return value

    def ocr_put(self, key, value):
        self._ocr[key] = value
        self._ocr.move_to_end(key)
        while len(self._ocr) > self.ocr_capacity:
            self._ocr.popitem(last=False)

    def wrap_ocr(self, ocr):
        if isinstance(ocr, CachedOcr) and ocr._cache is self:
            self.activate_ocr(ocr._ocr)
            return ocr
        if isinstance(ocr, CachedOcr):
            ocr = ocr._ocr
        self.activate_ocr(ocr)
        return CachedOcr(ocr, self) if ocr is not None else None

    def activate_ocr(self, engine):
        if self._ocr_engine is not engine:
            self._ocr_engine = engine
            self._ocr.clear()
            self.header_anchor = None

    # ---------------------------------------------------------------- 观测
    def snapshot(self) -> dict:
        data = dict(self.stats)
        board_total = data["board_hit"] + data["board_miss"]
        ocr_total = data["ocr_hit"] + data["ocr_miss"]
        data["board_rate"] = round(data["board_hit"] / board_total, 3) if board_total else 0.0
        data["ocr_rate"] = round(data["ocr_hit"] / ocr_total, 3) if ocr_total else 0.0
        data["ocr_entries"] = len(self._ocr)
        return data

    def reset_stats(self):
        for key in self.stats:
            self.stats[key] = 0


class CachedOcr:
    """OCR 可调用体的缓存外壳：输入像素相同 → 直接复用上次结果。"""

    def __init__(self, ocr, cache: VisionCache):
        self._ocr = ocr
        self._cache = cache

    def __call__(self, img, *args, **kwargs):
        self._cache.activate_ocr(self._ocr)
        arr = img if isinstance(img, np.ndarray) else np.asarray(img)
        key = (
            arr.shape,
            arr.dtype.str,
            _digest(arr),
            args,
            tuple(sorted(kwargs.items())),
        )
        hit = self._cache.ocr_get(key)
        if hit is not _MISS:
            return hit
        result = self._ocr(arr, *args, **kwargs)
        self._cache.ocr_put(key, result)
        return result

    def __getattr__(self, name):
        """未缓存的属性（如 reader / backend）透传给真实实现。"""
        return getattr(self._ocr, name)

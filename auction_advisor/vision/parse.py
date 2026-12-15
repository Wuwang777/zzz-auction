"""
绝区零 拍卖小游戏 —— 视觉与 OCR 解析模块 (v8)
支持从大厅匹配到结算重开的全流程状态解析：
  - 大厅与匹配流转: lobby / matching / match_found / stage_popup
  - 对局内核心阶段: buy / public / clue_bid / clue_log / rush / final_bid / settle
  - 12x10 棋盘解析: 含明牌 355 图鉴卡精确查价、边框连续性防彩图黑线误切分、白底表情气泡防粘连
"""

import colorsys
import copy
import hashlib
import re
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image
from .. import confirmation
from ..agents import identify_agent
from ..conversion import STAGE as CONVERSION_STAGE, normalize_dialog, read_dialog

from ..vision_features import ART_SZ, art_feature as _art_feature, icon_mask as _icon_mask
from .cache import _MISS, VisionCache, _digest, copy_board


BOARD_BOX = (178, 157, 718, 610)
COLS, ROWS = 12, 10
ALL_SHAPES = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3)]

_CW = (BOARD_BOX[2] - BOARD_BOX[0]) / COLS
_CH = (BOARD_BOX[3] - BOARD_BOX[1]) / ROWS
_CELL_RECTS = tuple(
    tuple(
        (
            int(round(BOARD_BOX[0] + c * _CW)),
            int(round(BOARD_BOX[1] + r * _CH)),
            int(round(BOARD_BOX[0] + (c + 1) * _CW)),
            int(round(BOARD_BOX[1] + (r + 1) * _CH)),
        )
        for c in range(COLS)
    )
    for r in range(ROWS)
)
# Exact bounding box covering all gray reads in parse_board (cells + ±2..+3 seam strips)
_GRAY_GX0, _GRAY_GY0 = 176, 155
_GRAY_CROP_BOX = (_GRAY_GX0, _GRAY_GY0, 721, 613)
_TIMER_STAGES = ("buy", "clue_bid", "final_bid")
_TIMER_STAGE_LABELS = ("线索购买", "线索拍卖", "出价阶段")
_HEADER_TIMER = (slice(4, 40), slice(522, 558))
_HEADER_TIMER_SEARCH = (slice(4, 51), slice(514, 565))

_RE_AMOUNT_TOKEN = re.compile(r"-?\d+(?:[.,]+\d+)*")
_RE_GROUPED_AMOUNT = re.compile(r"-?\d{1,3}(?:[.,]\d{3})+")
_AMOUNT_TRANSLATION = str.maketrans({"，": ",", "．": ".", " ": None})
_RE_ROUND_NUM = re.compile(r"第(\d)回合")
_RE_TILDE_SPLIT = re.compile(r"[~～]")
_RE_HAS_DIGIT = re.compile(r"\d")
_RE_POPUP_ROUND = re.compile(r"第(\d)")
_RE_LOW_TIER = re.compile(r"/0(?:\D|$)")
_RE_PUB_PRICE_END = re.compile(r"\d[,\.]000$")
_RE_BIDDER_P = re.compile(r"[234]P")


def _fast_percentile_1d(arr: np.ndarray, q: float) -> float:
    flat = arr.ravel()
    n = flat.size
    if n == 1:
        return float(flat[0])
    idx = (q / 100.0) * (n - 1)
    lo = int(idx)
    hi = lo + 1 if lo + 1 < n else lo
    if lo == hi:
        return float(np.partition(flat, lo)[lo])
    part = np.partition(flat, (lo, hi))
    return float(part[lo] + (idx - lo) * (part[hi] - part[lo]))


def _classify_rgb(r, g, b):
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h *= 360.0
    if v < 0.22:
        return "?"
    if s < 0.2:
        return "U" if v > 0.3 else "?"
    if h < 22 or h >= 330:
        return "Z"
    if h < 72:
        return "S"
    if h < 175:
        return "C"
    if h < 252:
        return "B"
    return "A"


def _first_int(text):
    """Read a whole coin amount, including OCR dots in place of grouping commas."""
    nums = _RE_AMOUNT_TOKEN.findall(text.translate(_AMOUNT_TRANSLATION))
    if not nums:
        return None
    # Validate the entire token before stripping separators: never read 3.248,250 as 248250.
    for num in nums:
        if ("," in num or "." in num) and not _RE_GROUPED_AMOUNT.fullmatch(num):
            return None
    return int(max(nums, key=len).replace(",", "").replace(".", ""))


def _recognize_timer(ocr, timer_pixels, min_confidence=0.45):
    pad = np.full((48, 72, 3), (18, 18, 20), dtype=np.uint8)
    h, w = timer_pixels.shape[:2]
    y, x = (48 - h) // 2, (72 - w) // 2
    pad[y:y + h, x:x + w] = timer_pixels
    try:
        lines, _ = ocr(pad, use_det=False)
        if lines:
            raw = str(lines[0][0]).strip()
            confidence = float(lines[0][1])
            if raw.isascii() and raw.isdigit() and len(raw) <= 2 and int(raw) <= 60 and confidence >= min_confidence:
                return raw, confidence
    except Exception:
        pass
    return None


@dataclass
class _HeaderAnchor:
    mask: np.ndarray
    key: bytes
    timer_key: bytes
    lines: list
    timer_index: int
    wide_timer: bool


def _static_header_key(header, mask):
    static = header.copy()
    static[_HEADER_TIMER_SEARCH][mask] = 0
    return _digest(static)


def _header_anchor(header, lines):
    header_text = "\n".join(text.replace(" ", "") for _, text, _ in lines or ())
    if not any(label in header_text for label in _TIMER_STAGE_LABELS):
        return None
    boxes = []
    timer_indices = []
    search_rows, search_cols = _HEADER_TIMER_SEARCH
    timer_rows, timer_cols = _HEADER_TIMER
    for index, (box, text, _) in enumerate(lines):
        xs, ys = zip(*box)
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        boxes.append((x0, y0, x1, y1))
        text = text.replace(" ", "")
        if (text in ("O", "o") or (text.isascii() and text.isdigit() and len(text) <= 2 and int(text) <= 60)):
            if (search_cols.start <= x0 <= x1 <= search_cols.stop
                    and search_rows.start <= y0 <= y1 <= search_rows.stop
                    and timer_cols.start <= (x0 + x1) / 2 <= timer_cols.stop):
                timer_indices.append(index)
    if len(timer_indices) != 1:
        return None
    timer_index = timer_indices[0]
    search_patch = header[_HEADER_TIMER_SEARCH]
    mask = np.ones(search_patch.shape[:2], dtype=bool)
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        if index == timer_index:
            continue
        # Keep other text in the exact key even if its detection box overlaps the clock.
        left = max(0, int(x0) - search_cols.start)
        top = max(0, int(y0) - search_rows.start)
        right = min(mask.shape[1], int(x1) + 1 - search_cols.start)
        bottom = min(mask.shape[0], int(y1) + 1 - search_rows.start)
        if left < right and top < bottom:
            mask[top:bottom, left:right] = False
    x0, y0, x1, y1 = boxes[timer_index]
    wide_timer = not (timer_cols.start <= x0 <= x1 <= timer_cols.stop and timer_rows.start <= y0 <= y1 <= timer_rows.stop)
    return _HeaderAnchor(mask, _static_header_key(header, mask), _digest(search_patch), lines, timer_index, wide_timer)


def _check_match_found_visuals(rgb):
    """在匹配成功弹窗中精确检测：
    - self_ready: 1P 头像右上角 (404..434, 378..410) 是否已出现绿色准备勾
    - all_ready: 全部 4 名玩家头像右上角是否均已出现绿色勾（即将正常进入房间，非拒接！）
    - any_declined: 任意头像右上角出现红色拒绝叉，或中间倒计时进度条 (y:333..347) 变红！
    - bar_almost_out: 绿色倒计时条剩余长度极短 (< 240px)，可能即将超时未点接受
    """

    p1 = rgb[378:410, 404:434].astype(np.int16)
    green_px = int(
        (
            (p1[:, :, 1] > 155)
            & (p1[:, :, 1] > p1[:, :, 0] + 55)
            & (p1[:, :, 1] > p1[:, :, 2] + 55)
        ).sum()
    )
    self_ready = green_px >= 25
    ready_cnt = 0
    for ax in (404, 566, 728, 890):
        patch = rgb[376:412, ax : ax + 38].astype(np.int16)
        gpx = int(
            (
                (patch[:, :, 1] > 155)
                & (patch[:, :, 1] > patch[:, :, 0] + 55)
                & (patch[:, :, 1] > patch[:, :, 2] + 55)
            ).sum()
        )
        if gpx >= 20:
            ready_cnt += 1
    all_ready = ready_cnt >= 4
    avatars = rgb[376:412, 395:935].astype(np.int16)
    red_badge = int(
        (
            (avatars[:, :, 0] > 165)
            & (avatars[:, :, 0] > avatars[:, :, 1] + 75)
            & (avatars[:, :, 0] > avatars[:, :, 2] + 75)
        ).sum()
    )
    bar = rgb[333:347, 40:900].astype(np.int16)
    red_bar = int(
        (
            (bar[:, :, 0] > 180)
            & (bar[:, :, 0] > bar[:, :, 1] + 90)
            & (bar[:, :, 0] > bar[:, :, 2] + 90)
        ).sum()
    )
    any_declined = red_badge >= 22 or red_bar >= 400
    full_bar = rgb[333:347, 0:1280].astype(np.int16)
    green_cols = (
        (full_bar[:, :, 1] > 160) & (full_bar[:, :, 0] > 100) & (full_bar[:, :, 2] < 90)
    ).any(axis=0)
    green_w = int(np.where(green_cols)[0].max()) if green_cols.any() else 0
    bar_almost_out = 0 < green_w < 240 and not any_declined and not all_ready
    return self_ready, all_ready, any_declined, bar_almost_out


class VisionAnalyzer:
    def __init__(self, templates):
        self.templates = templates
        self.cache = VisionCache()
        if templates.icons:
            self._icon_names = tuple(templates.icons.keys())
            self._icon_matrix = np.stack(
                [templates.icons[name].ravel() for name in self._icon_names]
            ).astype(np.float32, copy=False)
        else:
            self._icon_names = ()
            self._icon_matrix = None
        self._card_matrices = {
            key: np.stack([c["vec"] for c in cands]).astype(np.float32, copy=False)
            for key, cands in (templates.cards or {}).items()
            if cands
        }

    def _match_icon(self, rgb, bx0, by0, bx1, by1):
        if self._icon_matrix is None:
            return
        cx = int(round((bx0 + bx1) / 2.0))
        cy = int(round((by0 + by1) / 2.0))
        if cy - 14 < 0 or cx - 14 < 0 or cy + 14 > rgb.shape[0] or cx + 14 > rgb.shape[1]:
            return
        patch = rgb[cy - 14 : cy + 14, cx - 14 : cx + 14]
        m = _icon_mask(patch)
        frac = float(m.mean())
        if frac < 0.12 or frac > 0.78:
            return
        m = m - frac
        flat_m = m.ravel()
        nrm = float(np.linalg.norm(flat_m))
        if nrm < 0.001:
            return
        flat_m = flat_m / nrm
        scores = self._icon_matrix @ flat_m
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])
        return self._icon_names[best_idx] if best_score >= 0.58 else None

    def _match_full_artwork(self, orig_img, rgb, rar, w, h, bx0, by0, bx1, by1):
        key = (rar, w, h)
        cands = self.templates.cards.get(key)
        if not cands:
            return
        ix0, iy0 = int(bx0 + 7), int(by0 + 7)
        ix1, iy1 = int(bx1 - 7), int(by1 - 7)
        if ix1 - ix0 < 10 or iy1 - iy0 < 10:
            return
        spatial_std = float(rgb[iy0:iy1, ix0:ix1].astype(np.float32).std(axis=(0, 1)).mean())
        if spatial_std < 16.0:
            return
        sx = orig_img.width / 1280.0
        sy = orig_img.height / 720.0
        cx = (bx0 + bx1) * 0.5 * sx
        cy = (by0 + by1) * 0.5 * sy
        side = min((bx1 - bx0) * sx, (by1 - by0) * sy)
        half = side * 0.5
        patch = orig_img.crop((cx - half, cy - half, cx + half, cy + half))
        threshold = 0.61 if spatial_std >= 48.0 else 0.65
        art_key = (
            key, cx, cy, side, orig_img.mode, threshold,
            hashlib.blake2b(patch.tobytes(), digest_size=16).digest(),
        )
        cached = self.cache.art_get(art_key)
        if cached is not _MISS:
            return cached
        pvs = []
        for frac in (0.74, 0.78, 0.82, 0.85, 0.88, 0.91, 0.95):
            half = side * frac * 0.5
            scaled = orig_img.crop((cx - half, cy - half, cx + half, cy + half)).resize(
                (ART_SZ, ART_SZ), Image.BILINEAR
            )
            pvs.append(_art_feature(np.asarray(scaled, dtype=np.float32)))
        pvs.append(_art_feature(np.asarray(patch.resize((ART_SZ, ART_SZ), Image.BILINEAR), dtype=np.float32)))
        mat = self._card_matrices.get(key)
        if mat is not None and len(mat) == len(cands):
            scores = np.stack(pvs) @ mat.T
            flat_best = int(scores.argmax())
            best_sc = float(scores.ravel()[flat_best])
            best_c = cands[flat_best % len(cands)]
        else:
            best_sc, best_c = -1.0, None
            for pv in pvs:
                for c in cands:
                    sc = float((pv * c["vec"]).sum())
                    if sc > best_sc:
                        best_sc, best_c = sc, c
        result = best_c if best_sc >= threshold else None
        self.cache.art_put(art_key, result)
        return result

    def parse_board(self, img):
        orig_img = img
        if img.size != (1280, 720):
            img = img.resize((1280, 720), Image.BILINEAR)
        rgb = np.asarray(img, dtype=np.uint8)
        return self._parse_board_prepared(orig_img, img, rgb)

    def _parse_board_prepared(self, orig_img, img, rgb):
        cache_key = self.cache.board_key(rgb, orig_img, BOARD_BOX)
        cached = self.cache.board_get(cache_key)
        if cached is not _MISS:
            return copy_board(cached)
        frame_band = rgb[633:641, 280:500]
        if float(frame_band.mean()) < 30.0 and float(frame_band.max()) < 55.0:
            self.cache.board_put(cache_key, None)
            return
        bezel = rgb[160:605, 162:176]
        st_rows = np.where((bezel[:, :, 0] > 235) & (bezel[:, :, 1] > 235) & (bezel[:, :, 2] > 235))[0]
        sticker_y_span = (
            (int(st_rows.min() + 160), int(st_rows.max() + 160)) if len(st_rows) >= 15 else None
        )
        gx0, gy0 = _GRAY_GX0, _GRAY_GY0
        gray = np.asarray(img.crop(_GRAY_CROP_BOX).convert("L"), dtype=np.int16)
        x0, y0, x1, y1 = BOARD_BOX
        cw, ch = _CW, _CH

        cell_p92 = np.zeros((ROWS, COLS), dtype=np.float32)
        cell_med = np.zeros((ROWS, COLS), dtype=np.float32)
        for r in range(ROWS):
            row_rects = _CELL_RECTS[r]
            ry0 = row_rects[0][1] + 4 - gy0
            ry1 = row_rects[0][3] - 4 - gy0
            row_gray = gray[ry0:ry1]
            row_patches = np.stack([
                row_gray[:, cx0 + 4 - gx0 : cx1 - 4 - gx0].ravel()
                for cx0, _, cx1, _ in row_rects
            ])
            n_px = row_patches.shape[1]
            idx50 = 0.5 * (n_px - 1)
            lo50 = int(idx50)
            hi50 = lo50 + 1 if lo50 + 1 < n_px else lo50
            f50 = idx50 - lo50
            idx92 = 0.92 * (n_px - 1)
            lo92 = int(idx92)
            hi92 = lo92 + 1 if lo92 + 1 < n_px else lo92
            f92 = idx92 - lo92
            part = np.partition(row_patches, (lo50, hi50, lo92, hi92), axis=1)
            cell_med[r] = part[:, lo50] + f50 * (part[:, hi50] - part[:, lo50])
            cell_p92[r] = part[:, lo92] + f92 * (part[:, hi92] - part[:, lo92])
        is_black = cell_p92 < 38.0

        def same_horiz(r, c):
            if is_black[r, c] or is_black[r, c + 1]:
                return False
            _, cy0, cx1, cy1 = _CELL_RECTS[r][c]
            gcx1 = cx1 - gx0
            gcy0 = cy0 - gy0
            gcy1 = cy1 - gy0
            strip = gray[gcy0 + 10 : gcy1 - 10, gcx1 - 2 : gcx1 + 3]
            if c <= 1 and float(strip.mean()) >= 228.0:
                return False
            seam = float(strip.mean(axis=0).min())
            ref = min(float(cell_med[r, c]), float(cell_med[r, c + 1]))
            if seam >= max(20.0, min(52.0, ref * 0.72)):
                return True
            top_b = float(gray[gcy0 + 2 : gcy0 + 6, gcx1 - 2 : gcx1 + 3].max(axis=0).min())
            bot_b = float(gray[gcy1 - 6 : gcy1 - 2, gcx1 - 2 : gcx1 + 3].max(axis=0).min())
            return max(top_b, bot_b) >= 62.0 and seam >= 28.0

        def same_vert(r, c):
            if is_black[r, c] or is_black[r + 1, c]:
                return False
            cx0, _, cx1, cy1 = _CELL_RECTS[r][c]
            gcx0 = cx0 - gx0
            gcx1 = cx1 - gx0
            gcy1 = cy1 - gy0
            strip = gray[gcy1 - 2 : gcy1 + 3, gcx0 + 10 : gcx1 - 10]
            if c <= 1 and float(strip.mean()) >= 228.0:
                return False
            seam = float(strip.mean(axis=1).min())
            ref = min(float(cell_med[r, c]), float(cell_med[r + 1, c]))
            if seam >= max(20.0, min(52.0, ref * 0.72)):
                return True
            lft_b = float(gray[gcy1 - 2 : gcy1 + 3, gcx0 + 2 : gcx0 + 6].max(axis=1).min())
            rgt_b = float(gray[gcy1 - 2 : gcy1 + 3, gcx1 - 6 : gcx1 - 2].max(axis=1).min())
            return max(lft_b, rgt_b) >= 62.0 and seam >= 28.0

        vis = np.zeros((ROWS, COLS), dtype=bool)
        items = []
        for r in range(ROWS):
            for c in range(COLS):
                if vis[r, c] or is_black[r, c]:
                    continue
                q = deque([(r, c)])
                vis[r, c] = True
                comp = []
                while q:
                    cr, cc = q.popleft()
                    comp.append((cr, cc))
                    if cc + 1 < COLS and not vis[cr, cc + 1] and same_horiz(cr, cc):
                        vis[cr, cc + 1] = True
                        q.append((cr, cc + 1))
                    if cc - 1 >= 0 and not vis[cr, cc - 1] and same_horiz(cr, cc - 1):
                        vis[cr, cc - 1] = True
                        q.append((cr, cc - 1))
                    if cr + 1 < ROWS and not vis[cr + 1, cc] and same_vert(cr, cc):
                        vis[cr + 1, cc] = True
                        q.append((cr + 1, cc))
                    if cr - 1 >= 0 and not vis[cr - 1, cc] and same_vert(cr - 1, cc):
                        vis[cr - 1, cc] = True
                        q.append((cr - 1, cc))
                rs = [p[0] for p in comp]
                cs = [p[1] for p in comp]
                r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
                w, h = c1 - c0 + 1, r1 - r0 + 1
                bx0, by0, _, _ = _CELL_RECTS[r0][c0]
                _, _, bx1, by1 = _CELL_RECTS[r1][c1]
                top = rgb[by0 + 2 : by0 + 5, bx0 + 8 : bx1 - 8].reshape(-1, 3)
                bot = rgb[by1 - 5 : by1 - 2, bx0 + 8 : bx1 - 8].reshape(-1, 3)
                lft = rgb[by0 + 8 : by1 - 8, bx0 + 2 : bx0 + 5].reshape(-1, 3)
                rgt = rgb[by0 + 8 : by1 - 8, bx1 - 5 : bx1 - 2].reshape(-1, 3)
                ring = np.vstack([top, bot, lft, rgt])
                lum = ring.mean(axis=1)
                bright = ring[lum >= _fast_percentile_1d(lum, 60)]
                med = np.median(bright, axis=0)
                rar = _classify_rgb(med[0], med[1], med[2])
                dashed = False
                if w == 1 and h == 1 and rar in "ZSABCU":
                    edges_v = [
                        rgb[by0 + 1 : by0 + 5, bx0 + 6 : bx1 - 6].max(axis=(0, 2)).astype(np.float32)
                    ]
                    if r0 < ROWS - 1:
                        edges_v.append(
                            rgb[by1 - 5 : by1 - 1, bx0 + 6 : bx1 - 6].max(axis=(0, 2)).astype(np.float32)
                        )
                    for ev_1d in edges_v:
                        hi_v = _fast_percentile_1d(ev_1d, 90)
                        thresh_v = min(hi_v - 35.0, hi_v * 0.72)
                        if hi_v > 95.0 and float((ev_1d < thresh_v).mean()) > 0.18:
                            dashed = True
                            break
                fbx0, fby0 = x0 + c0 * cw, y0 + r0 * ch
                fbx1, fby1 = x0 + (c1 + 1) * cw, y0 + (r1 + 1) * ch
                if sticker_y_span is not None and c0 == 0 and c1 <= 1 and rar == "U":
                    sy0, sy1 = sticker_y_span
                    if fby0 < sy1 + 12 and fby1 > sy0 - 12:
                        st_patch = rgb[int(fby0 + 3) : int(fby1 - 3), int(fbx0 + 3) : int(fbx1 - 3)]
                        if st_patch.size > 0:
                            white_frac = float(
                                (
                                    (st_patch[:, :, 0] > 238)
                                    & (st_patch[:, :, 1] > 238)
                                    & (st_patch[:, :, 2] > 238)
                                ).mean()
                            )
                            if white_frac >= 0.15:
                                for cr_s, cc_s in comp:
                                    is_black[cr_s, cc_s] = True
                                continue
                cat = self._match_icon(rgb, bx0, by0, bx1, by1)
                item_rec = dict(
                    r=r0, c=c0, w=w, h=h, cells=len(comp), rarity=rar, dashed=dashed, category=cat
                )
                if not dashed and rar in "ZSABC" and cat is None:
                    art = self._match_full_artwork(orig_img, rgb, rar, w, h, fbx0, fby0, fbx1, fby1)
                    if art is not None:
                        item_rec["category"] = art["type"]
                        item_rec["exact_value"] = art["value"]
                        item_rec["exact_idx"] = art["idx"]
                        item_rec["full_info"] = True
                items.append(item_rec)
        for it in items:
            if not it["dashed"]:
                continue
            r0, c0 = it["r"], it["c"]
            feas = []
            for w, h in ALL_SHAPES:
                ok_shape = False
                for pr in range(max(0, r0 - h + 1), min(ROWS - h, r0) + 1):
                    for pc in range(max(0, c0 - w + 1), min(COLS - w, c0) + 1):
                        sub = is_black[pr : pr + h, pc : pc + w]
                        if int(sub.sum()) == w * h - 1:
                            ok_shape = True
                            break
                    if ok_shape:
                        break
                if ok_shape:
                    feas.append((w, h))
            it["feasible_shapes"] = feas or [(1, 1)]
        unknown = int(is_black.sum())
        board = dict(
            items=items,
            unknown_cells=unknown,
            revealed_cells=ROWS * COLS - unknown,
            has_chat_sticker=sticker_y_span is not None,
            # 暗格坐标（0 起算的行列），供复刻引擎的雅 R3+ 缺口约束使用。
            dark_cells=[[int(r), int(c)] for r, c in np.argwhere(is_black)],
        )
        self.cache.board_put(cache_key, board)
        return board

    def ensure_board_artwork(self, img, board):
        if not board or not img:
            return board
        orig_img = img
        if img.size != (1280, 720):
            img = img.resize((1280, 720), Image.BILINEAR)
        rgb = np.asarray(img, dtype=np.uint8)
        x0, y0, x1, y1 = BOARD_BOX
        cw, ch = (x1 - x0) / COLS, (y1 - y0) / ROWS
        for it in board.get("items") or []:
            if it.get("dashed") or it.get("rarity") not in "ZSABC" or it.get("exact_value") is not None:
                continue
            if it.get("category") is None:
                bx0 = x0 + it["c"] * cw
                by0 = y0 + it["r"] * ch
                bx1 = x0 + (it["c"] + it["w"]) * cw
                by1 = y0 + (it["r"] + it["h"]) * ch
                art = self._match_full_artwork(
                    orig_img, rgb, it["rarity"], it["w"], it["h"], bx0, by0, bx1, by1
                )
                if art is not None:
                    it["category"] = art["type"]
                    it["exact_value"] = art["value"]
                    it["exact_idx"] = art["idx"]
                    it["full_info"] = True
        return board

    def _read_header(self, header, ocr):
        anchor = self.cache.header_anchor
        if anchor is not None and anchor.key == _static_header_key(header, anchor.mask):
            search_patch = header[_HEADER_TIMER_SEARCH]
            timer_key = _digest(search_patch)
            if anchor.timer_key == timer_key:
                return anchor.lines
            if anchor.wide_timer:
                timer_pixels = search_patch.copy()
                timer_pixels[~anchor.mask] = (18, 18, 20)
            else:
                timer_pixels = header[_HEADER_TIMER]
            if timer := _recognize_timer(ocr, timer_pixels, min_confidence=0.75):
                lines = list(anchor.lines)
                box = lines[anchor.timer_index][0]
                lines[anchor.timer_index] = (box, *timer)
                self.cache.stats["timer_fast"] += 1
                anchor.timer_key = timer_key
                anchor.lines = lines
                return lines

        lines, _ = ocr(header)
        self.cache.header_anchor = _header_anchor(header, lines)
        return lines

    def parse_screen(self, img, ocr):
        """解析整帧画面，返回全流程结构化状态 dict"""

        ocr = self.cache.wrap_ocr(ocr)
        orig_img = img
        if img.size != (1280, 720):
            img = img.resize((1280, 720), Image.BILINEAR)
        rgb = np.asarray(img, dtype=np.uint8)
        state = dict(
            stage="other",
            round_num=0,
            timer=None,
            est_low=None,
            est_high=None,
            spent=0,
            board=None,
            clues=[],
            clue_bids=[],
            clue_log=[],
            public_clue="",
            bids=[],
            my_bid=0,
            bid_step=None,
            is_leading=False,
            settle=None,
            can_continue=True,
            log_on_table_tab=False,
            popup_hint="",
            self_ready=False,
            all_ready=False,
            any_declined=False,
            bar_almost_out=False,
            lobby_tier=None,
            lobby_agent=None,
            final_can_raise=True,
            big_bid_step=None,
            bid_quota=None,
            bid_failed=False,
            final_can_confirm=False,
            final_need_raise=False,
        )
        dialog_rgb = rgb
        if abs(orig_img.width / orig_img.height - 16 / 9) > 0.02:
            dialog_rgb = normalize_dialog(orig_img)
        confirmation_key = confirmation.read_dialog(dialog_rgb, ocr)
        if confirmation_key is not None:
            state.update(stage=confirmation.STAGE, confirmation=confirmation_key)
            return state
        conversion = read_dialog(dialog_rgb, ocr)
        if conversion is not None:
            state.update(stage=CONVERSION_STAGE, conversion=conversion)
            return state
        res = self._read_header(rgb[20:145, 100:1140], ocr)
        state["skill_lines"] = [text for _, text, _ in res or []]
        has_log_tab = False
        has_lobby_title = False
        for box, text, conf in res or []:
            cx = sum((p[0] for p in box)) / 4 + 100
            cy = sum((p[1] for p in box)) / 4 + 20
            t = text.replace(" ", "")
            if cy < 68:
                if "拍卖大亨" in t and cx < 260:
                    has_lobby_title = True
                m = _RE_ROUND_NUM.search(t)
                if m:
                    state["round_num"] = int(m.group(1))
                if "最终拍卖" in t:
                    state["round_num"] = 5
                if t in ("记录", "表格") and 720 <= cx <= 980:
                    has_log_tab = True
                elif "线索购买" in t:
                    state["stage"] = "buy"
                elif "公共线索" in t:
                    state["stage"] = "public"
                elif "线索拍卖" in t:
                    state["stage"] = "clue_bid"
                elif "出价阶段" in t:
                    state["stage"] = "final_bid"
                elif "抢拍阶段" in t:
                    state["stage"] = "rush"
                elif 600 <= cx <= 680:
                    if t.isdigit():
                        state["timer"] = int(t)
                    elif t in ("O", "o"):
                        state["timer"] = 0
            elif cy >= 100:
                if cx < 650 and ("~" in t or "～" in t):
                    parts = _RE_TILDE_SPLIT.split(t)
                    if len(parts) == 2:
                        state["est_low"] = _first_int(parts[0])
                        state["est_high"] = _first_int(parts[1])
                elif cx >= 850 and ("投入" in t or _RE_HAS_DIGIT.search(t)):
                    v = _first_int(t)
                    if v is not None:
                        state["spent"] = v
        if state["stage"] in _TIMER_STAGES and state["timer"] is None:
            if timer := _recognize_timer(ocr, rgb[24:60, 622:658]):
                state["timer"] = int(timer[0])
        if state["stage"] == "other" and has_log_tab:
            state["stage"] = "clue_log"
            tab_l = rgb[28:65, 700:830].astype(np.int16)
            tab_r = rgb[28:65, 845:985].astype(np.int16)
            yel_l = int(((tab_l[:, :, 0] > 180) & (tab_l[:, :, 1] > 165) & (tab_l[:, :, 2] < 70)).sum())
            yel_r = int(((tab_r[:, :, 0] > 180) & (tab_r[:, :, 1] > 165) & (tab_r[:, :, 2] < 70)).sum())
            if yel_r > yel_l + 50:
                state["log_on_table_tab"] = True
        if state["stage"] == "other":
            mres, _ = ocr(rgb[80:560, 360:920])
            m_texts = [
                (sum((p[0] for p in b)) / 4 + 360, sum((p[1] for p in b)) / 4 + 80, t.replace(" ", ""))
                for b, t, _ in mres or []
            ]
            joined = " ".join((t for _, _, t in m_texts))
            state["skill_lines"].extend(t for _, _, t in m_texts if t)
            if "匹配成功" in joined or "全员准备" in joined or ("拒绝" in joined and "准备" in joined):
                state["stage"] = "match_found"
                if "富豪场" in joined:
                    state["lobby_tier"] = "vip"
                elif "新贵场" in joined:
                    state["lobby_tier"] = "mid"
                sr, ar, dec, bout = _check_match_found_visuals(rgb)
                state["self_ready"] = sr
                state["all_ready"] = ar
                state["any_declined"] = dec
                state["bar_almost_out"] = bout
                return state
            if "匹配中" in joined or "取消匹配" in joined or "预计匹配时间" in joined:
                state["stage"] = "matching"
                return state
            banner_txt = " ".join((t for _, cy, t in m_texts if cy <= 200)).upper()
            if any((k in banner_txt for k in ("BID", "WON", "LOST", "IOST", "焉知", "失之交臂"))):
                state["stage"] = "settle"
                sres, _ = ocr(rgb[280:540, 260:560])
                nums = []
                for box, text, conf in sres or []:
                    cx = sum((p[0] for p in box)) / 4 + 260
                    cy = sum((p[1] for p in box)) / 4 + 280
                    v = _first_int(text)
                    if v is not None:
                        nums.append((cx, cy, v, text))
                box_val = next((v for cx, cy, v, _ in nums if 315 <= cy <= 355 and cx < 420), None)
                winner_cost = next((v for cx, cy, v, _ in nums if 315 <= cy <= 355 and cx >= 420), None)
                if box_val is not None and winner_cost is not None:
                    winner_pnl = box_val - winner_cost
                else:
                    winner_pnl = next((v for cx, cy, v, _ in nums if 380 <= cy <= 420), None)
                other_pnls = [v for cx, cy, v, t in nums if 498 <= cy <= 535 and ("+" in t or "-" in t)]
                state["settle"] = dict(
                    won="WON" in banner_txt,
                    box_value=box_val,
                    winner_cost=winner_cost,
                    winner_pnl=winner_pnl,
                    other_pnls=other_pnls,
                )
                return state
            popup_Band = [t for _, cy, t in m_texts if 265 <= cy <= 455]
            popup_str = " ".join(popup_Band)
            if (
                any(
                    (
                        k in popup_str
                        for k in (
                            "回合",
                            "线索购买",
                            "线索公示",
                            "线索拍卖",
                            "最终拍卖",
                            "抢拍",
                            "出价阶段",
                        )
                    )
                )
                and not has_lobby_title
            ):
                state["stage"] = "stage_popup"
                m_r = _RE_POPUP_ROUND.search(popup_str)
                if m_r:
                    state["round_num"] = int(m_r.group(1))
                state["popup_hint"] = popup_str[:28]
                return state
            if has_lobby_title or any(k in joined for k in ("大众场", "新贵场", "富豪场")):
                bres, _ = ocr(rgb[485:712, 860:1265])
                btxt = " ".join(t.replace(" ", "") for _, t, _ in bres or [])
                if "/100000" in btxt:
                    state["lobby_tier"] = "vip"
                elif "/50000" in btxt:
                    state["lobby_tier"] = "mid"
                elif _RE_LOW_TIER.search(btxt):
                    state["lobby_tier"] = "low"
                state["lobby_agent"] = identify_agent(btxt)
                compact = btxt.replace(" ", "")
                if any(s in compact for s in ("正在匹配", "匹配中", "取消匹配", "预计匹配时间")):
                    state["stage"] = "matching"
                    return state
                # 复用右下角 OCR。大厅标题本身不能证明按钮仍是「匹配」。
                button_words = []
                for box, text, _ in bres or []:
                    cx = sum(p[0] for p in box) / 4 + 860
                    cy = sum(p[1] for p in box) / 4 + 485
                    if 1060 <= cx <= 1240 and 660 <= cy <= 712:
                        button_words.append((cx, text))
                label = "".join(word for _, word in sorted(button_words)).replace(" ", "")
                state["lobby_match_visible"] = label in ("匹配", "开始匹配", "重新匹配")
                state["stage"] = "lobby"
                return state
            return state
        state["board"] = self._parse_board_prepared(orig_img, img, rgb)
        state["board_occluded"] = state["board"] is None
        if state["stage"] == "clue_log":
            lres, _ = ocr(rgb[100:660, 736:1215])
            boxes = []
            for box, text, conf in lres or []:
                cy = sum((p[1] for p in box)) / 4 + 100
                cx = sum((p[0] for p in box)) / 4 + 736
                boxes.append((cy, cx, text.strip()))
            boxes.sort(key=(lambda x: (x[0] // 14, x[1])))
            entries = []
            last_y = -999
            for cy, cx, t in boxes:
                if not entries or cy - last_y > 32:
                    entries.append(t)
                else:
                    entries[-1] += t
                last_y = cy
            state["clue_log"] = entries
            return state
        if state["stage"] == "public":
            rres, _ = ocr(rgb[155:695, 885:1205])
            pub_slots = ["", "", ""]
            saw_wait = False
            for box, text, conf in rres or []:
                cx = sum((p[0] for p in box)) / 4 + 885
                cy = sum((p[1] for p in box)) / 4 + 155
                t = text.strip()
                if cy < 595 and cx >= 895:
                    if "GIV" in t.upper() or t in ("V", "✓", "✔"):
                        continue
                    idx = 0 if cy < 300 else 1 if cy < 445 else 2
                    pub_slots[idx] += t
                else:
                    if not cy >= 625:
                        continue
                    if "等待" in t or "已确认" in t or "已准备" in t:
                        saw_wait = True
            pub_list = [
                s
                for s in pub_slots
                if len(s) >= 4
                if "?" not in s
                if "？" not in s
                if "已达上限" not in s
                if "已购买" not in s
                if not _RE_PUB_PRICE_END.search(s)
            ]
            state["public_clues"] = pub_list
            state["public_clue"] = pub_list[0] if pub_list else ""
            av1 = rgb[104:132, 118:145].astype(np.int16)
            green_1p = int(
                (
                    (av1[:, :, 1] > 160)
                    & (av1[:, :, 1] > av1[:, :, 0] + 55)
                    & (av1[:, :, 1] > av1[:, :, 2] + 55)
                ).sum()
            )
            state["can_continue"] = green_1p < 18 and not saw_wait
            return state
        if state["stage"] == "buy":
            rres, _ = ocr(rgb[155:695, 890:1205])
            cards = [dict(text="", price=None, bought=False) for _ in range(3)]
            saw_cont = False
            saw_wait = False
            for box, text, conf in rres or []:
                cy = sum((p[1] for p in box)) / 4 + 155
                t = text.strip()
                if cy >= 600:
                    if "1/1" in t or "2/2" in t:
                        cards[0]["bought"] = True
                    if "继续" in t:
                        saw_cont = True
                    if "等待" in t or "已确认" in t or "已准备" in t:
                        saw_wait = True
                    continue
                idx = 0 if cy < 300 else 1 if cy < 445 else 2
                if "已购买" in t:
                    cards[idx]["bought"] = True
                    cards[idx]["purchased"] = True
                elif "已达上限" in t:
                    cards[idx]["bought"] = True
                elif cy - (155 + idx * 145) > 85:
                    if t in ("免费", "0"):
                        cards[idx]["price"] = 0
                        continue
                    v = _first_int(t)
                    if v is None:
                        continue
                    if not v >= 500:
                        continue
                    cards[idx]["price"] = v
                else:
                    cards[idx]["text"] += t
            state["clues"] = cards
            state["buy_continue_visible"] = saw_cont
            state["can_continue"] = not saw_wait
            return state
        if state["stage"] == "clue_bid":
            rres, _ = ocr(rgb[155:595, 890:1195])
            cards = [
                dict(text="", cur_bid=0, next_bid=None, bidder=None, btn_enabled=True, closed=False)
                for _ in range(3)
            ]
            for box, text, conf in rres or []:
                cx = sum((p[0] for p in box)) / 4 + 890
                cy = sum((p[1] for p in box)) / 4 + 155
                idx = 0 if cy < 300 else 1 if cy < 445 else 2
                rel_y = cy - (155 + idx * 145)
                t = text.strip()
                if rel_y < 60:
                    cards[idx]["text"] += t
                elif rel_y < 105:
                    if _RE_BIDDER_P.fullmatch(t) and cx < 935:
                        cards[idx]["bidder"] = t
                    else:
                        v = _first_int(t)
                        if v is None:
                            continue
                        if not v >= 100:
                            continue
                        cards[idx]["cur_bid"] = v
                else:
                    v = _first_int(t)
                    if v is None:
                        continue
                    if not v >= 100:
                        continue
                    cards[idx]["next_bid"] = v
            for idx, c in enumerate(cards):
                by0 = 155 + idx * 145 + 106
                btn_patch = rgb[by0 : by0 + 32, 1055:1180]
                btn_p99 = _fast_percentile_1d(btn_patch.mean(axis=2), 99)
                c["btn_enabled"] = btn_p99 >= 175.0
                b_y0 = 155 + idx * 145 + 62
                badge = rgb[b_y0 : b_y0 + 32, 905:928].astype(np.int16)
                red1p = int(
                    ((badge[:, :, 0] > 175) & (badge[:, :, 1] < 85) & (badge[:, :, 2] < 85)).sum()
                )
                c["leading"] = c["cur_bid"] > 0 and red1p >= 18 and not c["btn_enabled"]
                c["closed"] = not c["btn_enabled"] and not c["leading"]
            state["clue_bids"] = cards
            return state
        if state["stage"] == "final_bid":
            rres, _ = ocr(rgb[165:695, 780:1200])
            rank_vals = []
            for box, text, conf in rres or []:
                cx = sum((p[0] for p in box)) / 4 + 780
                cy = sum((p[1] for p in box)) / 4 + 165
                t = text.replace(" ", "")
                if 170 <= cy <= 430 and 970 <= cx <= 1150:
                    v = _first_int(t)
                    if v is not None and (v == 0 or v >= 10000):
                        rank_vals.append((cy, v))
                elif 440 <= cy <= 495 and ("出价" in t or cx >= 950):
                    v = _first_int(t)
                    if v is not None and v >= 10000:
                        state["my_bid"] = v
                elif 500 <= cy <= 565 and "+" in t:
                    v = _first_int(t)
                    if v is not None and v >= 10000:
                        if 920 <= cx <= 1055:
                            state["bid_step"] = v
                        elif cx > 1055:
                            state["big_bid_step"] = v
                elif 585 <= cy <= 638:
                    if "次数" in t:
                        quota = re.search(r"次数\D*?(\d+)(?![\d.,，．])", t)
                        if quota and int(quota[1]) <= 20:
                            state["bid_quota"] = int(quota[1])
                    if "失败" in t or "高于当前" in t:
                        state["bid_failed"] = True
                elif 638 <= cy <= 695:
                    if "已领先" in t:
                        state["is_leading"] = True
                    elif "确认出价" in t:
                        state["final_can_confirm"] = True
                    elif "提高" in t or "请提" in t:
                        state["final_need_raise"] = True
            rank_vals.sort(key=(lambda x: x[0]))
            state["bids"] = [v for _, v in rank_vals]
            plus_patch = rgb[500:548, 930:1050]
            quota_ok = state["bid_quota"] is None or state["bid_quota"] > 0
            state["final_can_raise"] = (
                _fast_percentile_1d(plus_patch.mean(axis=2), 99) >= 170.0
                and state.get("timer") != 0
                and quota_ok
            )
        return state

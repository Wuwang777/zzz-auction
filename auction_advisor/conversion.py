"""Recognize the item-conversion dialog and recommend warehouse selections."""

import colorsys
import re

import numpy as np
from PIL import Image

from .contracts import ActionHint


STAGE = "conversion"
NEXT_RECT = (975 / 1920, 800 / 1080, 1250 / 1920, 860 / 1080)


def _point(x, y):
    return round(x * 2 / 3), round(y * 2 / 3)


def _sample(rgb, x, y):
    x, y = _point(x, y)
    return rgb[y - 2:y + 3, x - 2:x + 3]


def _color(pixel):
    hue, saturation, value = colorsys.rgb_to_hsv(*(pixel / 255))
    hue *= 360
    if saturation < 0.23 or value < 0.28:
        return None
    if hue <= 19 or hue >= 338:
        return "Z"
    if 28 <= hue <= 67:
        return "S"
    if 87 <= hue <= 172:
        return "C"
    if 185 <= hue <= 250:
        return "B"
    if 257 <= hue <= 320:
        return "A"
    return None


def _slot(rgb, row, col):
    x = 510 + col * 131.2
    y = 448 + row * 147.5
    colors = [
        _color(np.median(_sample(rgb, x + dx, y + dy), axis=(0, 1)))
        for dx, dy in ((12, 28), (13, 55), (97, 36), (97, 62), (14, 85), (90, 85), (57, 87))
    ]
    rarity = next((grade for grade in ("Z", "S", "A", "B", "C") if colors.count(grade) >= 4), None)
    cx, cy = _point(x + 97, y + 8)
    check = rgb[cy - 13:cy + 14, cx - 13:cx + 14]
    yy, xx = np.ogrid[-13:14, -13:14]
    distance = xx ** 2 + yy ** 2
    ring = check[(distance >= 9 ** 2) & (distance <= 13 ** 2)].astype(int)
    center = check[distance <= 7 ** 2].astype(int)
    ring_colored = (ring[:, 1] >= 110) & (ring[:, 2] <= 105) & (ring[:, 1] - ring[:, 2] >= 50)
    center_bright = center.max(axis=1) >= 130
    selected = None
    if ring_colored.mean() >= 0.30:
        if (center.max(axis=1) <= 65).mean() >= 0.96:
            selected = False
        elif center_bright.mean() >= 0.16:
            selected = True

    # Empty slots have no checkbox and only the dark placeholder and cross.
    x0, y0 = _point(x + 10, y + 20)
    x1, y1 = _point(x + 98, y + 88)
    empty = rarity is None and ring_colored.mean() < 0.12 and np.percentile(rgb[y0:y1, x0:x1], 95) < 58
    if empty:
        return None
    return {
        "index": row * 7 + col,
        "rarity": rarity,
        "selected": selected,
        "rect": ((x + 76) / 1920, (y - 13) / 1080, (x + 118) / 1920, (y + 29) / 1080),
    }


def normalize_dialog(image):
    width, height = image.size
    fit_width, fit_height = width, height
    if abs(width / height - 16 / 9) > 0.02:
        fit_width, fit_height = min(width, height * 16 / 9), min(height, width * 9 / 16)
    return np.asarray(image.resize(
        (1280, 720), Image.Resampling.BILINEAR,
        box=((width - fit_width) / 2, (height - fit_height) / 2,
             (width + fit_width) / 2, (height + fit_height) / 2),
    ))


def _has_dialog_layout(rgb):
    beige = np.median(_sample(rgb, 960, 275), axis=(0, 1))
    header = np.median(_sample(rgb, 960, 370), axis=(0, 1))
    button = _sample(rgb, 1004, 830).astype(int)
    green = (button[:, :, 1] >= 100) & (button[:, :, 1] - button[:, :, 0] > 65)
    return beige[0] >= 115 and beige[0] - beige[2] >= 25 and header.max() < 46 and green.mean() >= 0.26


def read_dialog(rgb, ocr):
    # Check the panel before doing OCR so ordinary auction frames take the existing path.
    if not _has_dialog_layout(rgb):
        return None
    result, _ = ocr(rgb[198:272, 318:958])
    text = re.sub(r"\s+", "", "".join(line[1] for line in result or ()))
    if not ("仓库" in text and ("选择物品" in text or "转化为竞拍硬币" in text)):
        # A probable modal must not fall through to a game-screen action.
        return {"items": [], "confirmed": False}
    return {"items": _read_items(rgb), "confirmed": True}


def _read_items(rgb):
    return [item for row in range(2) for col in range(7) if (item := _slot(rgb, row, col))]


def action_matches(image, retention, expected_key):
    rgb = normalize_dialog(image)
    if not _has_dialog_layout(rgb):
        return False
    dialog = {"items": _read_items(rgb), "confirmed": True}
    _, _, _, hints = advise(dialog, *retention)
    return bool(hints and hints[0].key == expected_key)


def advise(dialog, keep_z, keep_s):
    items = dialog["items"]
    targets = {rarity for rarity, enabled in (("Z", keep_z), ("S", keep_s)) if enabled}
    if not dialog["confirmed"]:
        return "正在核对物品转换", "无法确认弹窗文字，请检查转换页面。", "#ffd966", ()
    if not any(item["rarity"] is not None or item["selected"] is not None for item in items):
        return "正在核对物品转换", "未识别到有效藏品，请手动核对。", "#ffd966", ()
    requested = [item for item in items if item["rarity"] in targets]
    pending = [item for item in requested if item["selected"] is False]
    if pending:
        item = pending[0]
        label = f"保留 {item['rarity']} 级藏品"
        hint = ActionHint(f"conversion_keep_{item['index']}", item["rect"], label)
        confirmed = sum(item["selected"] is True for item in requested)
        return f"建议勾选第 {item['index'] + 1} 格", f"已确认保留 {confirmed}/{len(requested)} 件。", "#ffd966", (hint,)
    # Leave unknown grades as found. Only an unreadable checkbox needs review.
    if targets:
        for item in items:
            if item["selected"] is not None:
                continue
            slot = item["index"] + 1
            if item["rarity"] is None:
                return "请手动核对藏品", f"第 {slot} 格品级和勾选状态均不明。", "#ffd966", ()
            if item["rarity"] in targets:
                return "等待确认藏品勾选状态", f"请确认第 {slot} 格目标藏品已勾选。", "#ffd966", ()
    hint = ActionHint("conversion_next", NEXT_RECT, "下一步")
    detail = f"已确认保留 {len(requested)} 件目标藏品。" if requested else "当前没有需要按设置保留的藏品。"
    if targets and any(item["rarity"] is None and item["selected"] is False for item in items):
        detail += "未勾选的未知品级藏品将被转换。"
    return "建议点击「下一步」", detail, "#55ff88", (hint,)

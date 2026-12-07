"""Identify auction confirmation dialogs before interpreting the background."""

import re

from .action_hints import ActionHint


STAGE = "confirmation"

# Dialog coordinates on the normalized 1280 × 720 game client.
_BUTTONS = {
    "bid_limit_confirm": (548, 399, 732, 438),
    "bid_low_confirm": (548, 399, 732, 438),
    "coin_reward_confirm": (548, 468, 732, 506),
}
_TEXT_REGIONS = {
    "bid_limit_confirm": ((444, 330, 836, 368),),
    "bid_low_confirm": ((444, 330, 836, 368),),
    "coin_reward_confirm": ((601, 262, 679, 299), (603, 407, 677, 430)),
}
_COPY = {
    "bid_limit_confirm": ("竞拍次数已达上限", "本轮无法继续出价。", "确定"),
    "bid_low_confirm": ("出价过低，请按最新价格重新出价", "与对手同时出价导致价格已刷新，点击确定后重新出价。", "确定"),
    "coin_reward_confirm": ("已获得竞拍硬币", "点击确认关闭奖励弹窗。", "确认"),
}


def _button_region(key):
    left, top, right, bottom = _BUTTONS[key]
    return left + 7, top + 5, right - 7, bottom - 5


def recheck_regions(key):
    if key not in _BUTTONS:
        return ()
    regions = (*_TEXT_REGIONS[key], _button_region(key))
    return tuple((x0 / 1280, y0 / 720, x1 / 1280, y1 / 720) for x0, y0, x1, y1 in regions)


def _has_green_check(rgb, key):
    _, top, _, bottom = _BUTTONS[key]
    center = (top + bottom) // 2
    r, g, b = rgb[center - 9:center + 9, 559:577].transpose(2, 0, 1)
    if ((g >= 120) & (r < 80) & (b < 80)).mean() <= 0.3:
        return False
    return (rgb[center - 8:center + 8, 590:625].max(axis=2) < 75).mean() > 0.8


def read_dialog(rgb, ocr):
    candidates = [key for key in _BUTTONS if _has_green_check(rgb, key)]
    ocr_cache = {}
    for key in candidates:
        text_regions = _TEXT_REGIONS[key]
        x0, y0, x1, _ = text_regions[0]
        _, button_top, _, button_bottom = _button_region(key)
        crop_key = (x0, y0, x1, button_bottom)
        if crop_key not in ocr_cache:
            # Filter OCR lines by position to ignore the icon and the reward amount.
            ocr_cache[crop_key], _ = ocr(rgb[y0:button_bottom, x0:x1])
        result = ocr_cache[crop_key]
        body, button = [], []
        for box, text, confidence in result or ():
            if confidence < 0.65:
                continue
            y = y0 + sum(point[1] for point in box) / 4
            if button_top <= y <= button_bottom:
                button.append(text)
            elif any(top <= y <= bottom for _, top, _, bottom in text_regions):
                body.append(text)
        text = re.sub(r"\s+", "", "".join(body))
        label = re.sub(r"\s+", "", "".join(button))
        if label != _COPY[key][2]:
            continue
        if key == "bid_limit_confirm":
            if all(part in text for part in ("出价次数", "上限", "无法继续出价")):
                return key
        elif key == "bid_low_confirm":
            if "出价过低" in text or ("最新价格" in text and "重新出价" in text):
                return key
        elif "获得" in text and "竞拍硬币" in text:
            return key
    # Suppress underlying game actions while the candidate modal is visible.
    return "" if candidates else None


def advise(key):
    if not key:
        return "正在识别确认弹窗", "等待确认弹窗内容和按钮。", "#ffd966", ()
    head, detail, label = _COPY[key]
    x0, y0, x1, y1 = _BUTTONS[key]
    hint = ActionHint(key, (x0 / 1280, y0 / 720, x1 / 1280, y1 / 720), label)
    return f"{head}，建议点击「{label}」", detail, "#55ff88", (hint,)

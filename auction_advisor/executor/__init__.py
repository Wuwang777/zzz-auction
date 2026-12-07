"""执行器层：动作 → 屏幕。

只消费 `Action` / `ActionHint`，不解析中文文案、不认识棋盘。
"""

from . import click, coords, hints, overlay
from .click import Takeover, VK_F4, capture_action_patches
from .coords import ACTION_RECTS
from .hints import hint_for, hints_from_actions
from .overlay import GameOverlay

__all__ = [
    "Takeover", "VK_F4", "capture_action_patches", "GameOverlay",
    "ACTION_RECTS", "hint_for", "hints_from_actions", "click", "coords", "hints", "overlay",
]

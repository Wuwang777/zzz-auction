"""执行器层：把 `Action` 画到屏幕上、把点击发出去。

本层不认识棋盘、不解析中文文案；输入只有 `Action` / `ActionHint`。
"""

from __future__ import annotations

from ..contracts import Action, ActionHint, screen_hint_rect
from .coords import ACTION_RECTS


def hint_for(action: Action) -> ActionHint:
    """动作 → 渲染指令。坐标只从 ACTION_RECTS 取。"""
    return ActionHint(
        key=action.kind,
        rect=ACTION_RECTS[action.kind],
        label=action.label,
        color=action.color,
        secondary=action.secondary,
    )


def hints_from_actions(actions) -> tuple[ActionHint, ...]:
    return tuple(hint_for(action) for action in actions or ())


__all__ = ["ACTION_RECTS", "hint_for", "hints_from_actions", "screen_hint_rect"]

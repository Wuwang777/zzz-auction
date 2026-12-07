"""兼容层：动作推导已迁到 `solver/actions.py`，渲染已迁到 `executor/hints.py`。

保留本模块是为了让既有调用点（scanner / takeover / 测试）继续可用，
新代码请直接使用 `solver.derive_actions` + `executor.hints_from_actions`。
"""

from __future__ import annotations

from .contracts import ActionHint, screen_hint_rect
from .executor.coords import ACTION_RECTS
from .executor.hints import hints_from_actions
from .solver.actions import derive_actions, derive_actions_from_advice


def _hint(key: str, label: str, color: str = "#00FF9C", secondary: bool = False) -> ActionHint:
    return ActionHint(key=key, rect=ACTION_RECTS[key], label=label, color=color, secondary=secondary)


def resolve_action_hints(
    stage: str, state: dict, advice: dict, ui_ctx: dict | None = None
) -> tuple[ActionHint, ...]:
    """根据当前阶段与估值引擎建议，解析应在游戏画面上高亮的操作按钮列表。"""
    return hints_from_actions(derive_actions_from_advice(stage, state, advice, ui_ctx))


__all__ = [
    "ActionHint",
    "ACTION_RECTS",
    "resolve_action_hints",
    "screen_hint_rect",
    "derive_actions",
    "hints_from_actions",
]

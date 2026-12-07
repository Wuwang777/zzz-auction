"""三层之间唯一共享的类型定义。

依赖规则（由 tests/test_architecture.py 强制）：
    vision  ──▶ contracts ◀── solver
    executor ──▶ contracts
    pipeline ──▶ 以上全部（唯一允许的组装点）

本模块不得 import 包内任何其它模块。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable

# ---------------------------------------------------------------- 渲染原语


@dataclass(frozen=True)
class ActionHint:
    """要在游戏画面上高亮的一个按钮（归一化 16:9 坐标）。"""

    key: str
    rect: tuple[float, float, float, float]
    label: str
    color: str = "#00FF9C"
    secondary: bool = False


def screen_hint_rect(bounds: dict, hint: ActionHint):
    """把归一化坐标映射到屏幕物理像素。"""
    width, height = bounds["width"], bounds["height"]
    target_ratio = 16 / 9
    game_width, game_height = width, height
    if abs(width / height - target_ratio) > 0.02:
        game_width = min(width, height * target_ratio)
        game_height = min(height, width / target_ratio)
    left = bounds["left"] + (width - game_width) / 2
    top = bounds["top"] + (height - game_height) / 2
    x1, y1, x2, y2 = hint.rect
    return (
        left + x1 * game_width,
        top + y1 * game_height,
        left + x2 * game_width,
        top + y2 * game_height,
    )


# ---------------------------------------------------------------- 求解器输出


@dataclass(frozen=True)
class Action:
    """结构化动作。求解器只产出这个，不认识屏幕坐标。"""

    kind: str
    label: str = ""
    color: str = "#00FF9C"
    secondary: bool = False
    slot: int | None = None
    max_price: int | None = None


@dataclass(frozen=True)
class Decision:
    """求解结果：数值 + 结构化动作 + 给人看的文案。"""

    headline: str = ""
    detail: str = ""
    color: str = "#ffffff"
    ev: dict | None = None
    actions: tuple[Action, ...] = ()
    stage: str = ""
    raw: dict | None = None

    @classmethod
    def from_advice(cls, advice: dict | None, actions: Iterable[Action] = (), stage: str = "") -> "Decision":
        advice = advice or {}
        return cls(
            headline=str(advice.get("headline") or ""),
            detail=str(advice.get("detail") or ""),
            color=str(advice.get("color") or "#ffffff"),
            ev=advice.get("ev"),
            actions=tuple(actions),
            stage=stage or str(advice.get("stage") or ""),
            raw=dict(advice),
        )

    def as_advice(self) -> dict:
        """兼容旧消费者：仍然可以当作 advice dict 使用。"""
        if self.raw is not None:
            return dict(self.raw)
        out = {
            "headline": self.headline,
            "detail": self.detail,
            "color": self.color,
            "ev": self.ev,
        }
        if self.stage:
            out["stage"] = self.stage
        return out


# ---------------------------------------------------------------- 视觉输出


@dataclass(frozen=True)
class Observation:
    """视觉层维护出来的一帧可信观测。

    `state` 保留识别层的完整结构（既有键名一律不改），
    Observation 只在其上提供类型化的读取入口，保证求解器不靠猜字段名。
    """

    state: dict = field(default_factory=dict)
    frame_id: int = 0
    captured_at: float = 0.0
    region_version: int = 0
    match_epoch: int = 0
    stage_epoch: int = 0

    def get(self, key: str, default=None):
        return self.state.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.state

    def __getitem__(self, key: str):
        return self.state[key]

    @property
    def stage(self) -> str:
        return str(self.state.get("stage") or "other")

    @property
    def round_num(self) -> int:
        return int(self.state.get("round_num") or 0)

    @property
    def timer(self) -> int | None:
        value = self.state.get("timer")
        return None if value is None else int(value)

    @property
    def board(self) -> dict | None:
        return self.state.get("board")

    @property
    def clues(self) -> Sequence[dict]:
        return tuple(self.state.get("clues") or ())

    @property
    def bids(self) -> Sequence[int]:
        return tuple(self.state.get("bids") or ())

    def as_dict(self) -> dict:
        return self.state

    def replace(self, **changes) -> "Observation":
        data = dict(self.__dict__)
        data.update(changes)
        return Observation(**data)


# ---------------------------------------------------------------- 求解上下文


@dataclass(frozen=True)
class SolveContext:
    """求解器需要的全部外部输入。只读，不持有引擎。"""

    catalog: Any = None
    tier: str = "mid"
    tier_rule: Any = None
    strategy: Any = None
    agent: str = "miyabi"
    risk_mode: str = "conservative"
    max_round: int = 0
    ui_ctx: dict = field(default_factory=dict)
    text_clues: tuple = ()
    cell_ev: int = 0
    history: Any = None


@runtime_checkable
class Solver(Protocol):
    """一个策略 = 一个求解器。"""

    id: str

    def solve(self, obs: Observation, ctx: SolveContext) -> Decision: ...


# ---------------------------------------------------------------- 视觉/执行事件


@dataclass(frozen=True)
class VisionEvent:
    """视觉层产出的观测事件（携带版本，供下游丢弃过期结果）。"""

    observation: Observation
    backend: str = ""


@dataclass(frozen=True)
class ApplyResult:
    """执行器的回执。"""

    hints: tuple[ActionHint, ...] = ()
    patches: tuple[bytes, ...] = ()
    bid: int = 0


Observer = Callable[[], Observation | None]

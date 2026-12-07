"""把现有估值引擎包装成标准求解器接口。

说明（本阶段的边界）：两种策略的数值实现仍在 `valuation.py` 内部按
`strategy.engine` 分派，这里负责的是**接口层**的统一 —— 输入统一成
`Observation` + `SolveContext`，输出统一成 `Decision`（含结构化 `Action`）。
执行器从此只认 `Action.kind`，不再解析中文文案。
"""

from __future__ import annotations

from ..contracts import Decision, Observation, SolveContext
from .actions import derive_actions_from_advice


class ValuationSolver:
    """规则 / 复刻两种引擎共用的适配外壳。"""

    id = "rules"
    engine_name = "rules"

    def __init__(self, engine, strategy_id: str | None = None):
        self.engine = engine
        self.strategy_id = strategy_id or getattr(engine, "strategy_id", "")

    # -- Solver 协议 ---------------------------------------------------
    def solve(self, obs: Observation, ctx: SolveContext) -> Decision:
        state = obs.state
        advice = self.engine.advise(
            state,
            list(ctx.text_clues or ()),
            agent_mode=ctx.agent,
            max_round=ctx.max_round,
            tier=ctx.tier,
            ui_ctx=ctx.ui_ctx,
            risk_mode=ctx.risk_mode,
        ) or {}
        actions = derive_actions_from_advice(obs.stage, state, advice, ctx.ui_ctx)
        return Decision.from_advice(advice, actions, obs.stage)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试
        return f"<{type(self).__name__} id={self.id!r} strategy={self.strategy_id!r}>"


class RuleSolver(ValuationSolver):
    """规则估值策略（新贵场-星见雅）。"""

    id = "rules"
    engine_name = "rules"


class ExactCalcSolver(ValuationSolver):
    """精确组合估值策略（富豪场-叶瞬光）。"""

    id = "exact_calc"
    engine_name = "exact_calc"


def solver_for(engine, strategy_id: str | None = None) -> ValuationSolver:
    """按当前策略的 engine 字段选出求解器。"""
    strategy = getattr(engine, "strategy", None)
    engine_name = str(getattr(strategy, "engine", "") or "rules")
    cls = ExactCalcSolver if engine_name == "exact_calc" else RuleSolver
    return cls(engine, strategy_id)

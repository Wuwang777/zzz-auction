"""求解器层：每个策略对应一种求解器。

对外只暴露 `Solver.solve(obs, ctx) -> Decision`。
本层不认识屏幕、不认识鼠标、不截图。
"""

from __future__ import annotations

from .actions import derive_actions, derive_actions_from_advice
from .valuation_solver import ExactCalcSolver, RuleSolver, ValuationSolver, solver_for

__all__ = [
    "RuleSolver",
    "ExactCalcSolver",
    "ValuationSolver",
    "solver_for",
    "derive_actions",
    "derive_actions_from_advice",
]


def register(engine, strategy_id: str | None = None):
    """按策略选出求解器实例。"""
    return solver_for(engine, strategy_id)

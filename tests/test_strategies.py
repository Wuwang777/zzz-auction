import tempfile
import unittest
from pathlib import Path
import numpy as np

from auction_advisor.exact_calc_engine import (
    default_weights_path,
    final_value_weights,
    load_item_weights,
    red_count_weight,
    role_clue_score_adjust,
    tail_weight,
    value_weight,
)
from auction_advisor.catalog import load_catalog
from auction_advisor.storage import MatchStore
from auction_advisor.strategies import (
    DEFAULT_STRATEGY_ID,
    default_strategies_dir,
    default_strategy_profile,
    load_strategies,
)
from auction_advisor.tier_rules import MID_RULE, VIP_RULE
from auction_advisor.valuation import ValuationEngine
from auction_advisor.web_data import ready_payload


ROOT = Path(__file__).resolve().parents[1]


class StrategyProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = load_catalog(ROOT / "assets" / "catalog" / "items.csv")
        cls.strategies = load_strategies(default_strategies_dir())

    def test_bundled_strategies_loaded(self):
        self.assertNotIn("1205", self.strategies)
        self.assertIn("1207", self.strategies)
        self.assertIn("exact_calc", self.strategies)
        self.assertEqual(self.strategies["exact_calc"].engine, "exact_calc")
        self.assertEqual(self.strategies["1207"].name, "新贵场-星见雅")
        self.assertEqual(self.strategies["exact_calc"].name, "富豪场-叶瞬光")
        self.assertEqual(self.strategies["1207"].desc, "")
        self.assertEqual(self.strategies["exact_calc"].desc, "")
        self.assertEqual(DEFAULT_STRATEGY_ID, "1207")
        self.assertEqual(self.strategies["1207"].tiers["mid"].name, "新贵场")
        self.assertEqual(self.strategies["1207"].tiers["vip"].name, "富豪场")

    def test_builtin_fallback_used_when_no_strategy_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            strategies = load_strategies(Path(tmp))
        self.assertEqual(list(strategies), [DEFAULT_STRATEGY_ID])
        fallback = strategies[DEFAULT_STRATEGY_ID]
        self.assertEqual(fallback.tiers["mid"], MID_RULE)
        self.assertEqual(fallback.tiers["vip"], VIP_RULE)
        self.assertEqual(fallback.source_path, None)

    def test_engine_switch_strategy_and_zs_conservation(self):
        engine = ValuationEngine(self.items, lambda: iter(()), strategies=self.strategies)
        self.assertEqual(engine.strategy_id, DEFAULT_STRATEGY_ID)
        state = {
            "stage": "final_bid",
            "round_num": 4,
            "board": {
                "items": [
                    {"r": 0, "c": 0, "w": 2, "h": 2, "cells": 4, "rarity": "C", "dashed": False},
                    {"r": 5, "c": 8, "w": 2, "h": 2, "cells": 4, "rarity": "A", "dashed": False},
                ],
                "revealed_cells": 8,
                "unknown_cells": 112,
            },
        }
        clues = ["所有Z级藏品的总数量为1件。", "所有S级藏品的总数量为4件。"]
        r_1207 = engine.evaluate_board(state, clues, agent_mode="miyabi", max_round=4, tier="mid", risk_mode="aggressive")
        self.assertEqual(r_1207["strategy_id"], "1207")
        # 1207 accounts miss_z in z_accounted so Miyabi R3+ zeroes leftover dark cells
        self.assertEqual(r_1207["eff_unknown"], 0.0)
        # 与内置兜底相比，1207 的估值更保守
        baseline = ValuationEngine(
            self.items,
            lambda: iter(()),
            strategies={DEFAULT_STRATEGY_ID: default_strategy_profile()},
            strategy_id=DEFAULT_STRATEGY_ID,
        )
        r_base = baseline.evaluate_board(state, clues, agent_mode="miyabi", max_round=4, tier="mid", risk_mode="aggressive")
        self.assertLess(r_1207["ev_total"], r_base["ev_total"])
        engine.set_strategy("exact_calc")
        self.assertEqual(engine.strategy_id, "exact_calc")
        r_exact = engine.evaluate_board(state, clues, agent_mode="miyabi", max_round=4, tier="mid", risk_mode="aggressive")
        self.assertEqual(r_exact["strategy_id"], "exact_calc")

    def test_ready_payload_exposes_strategies(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MatchStore(Path(tmp))
            engine = ValuationEngine(self.items, store.iter_history, strategies=self.strategies)
            payload = ready_payload([], store, engine)
            keys = [s["k"] for s in payload["strategies"]]
            self.assertNotIn("1205", keys)
            self.assertIn("1207", keys)
            self.assertIn("exact_calc", keys)
            self.assertEqual(payload["prefs"]["strategy_id"], "1207")
            self.assertEqual([r["k"] for r in payload["risk"]], ["conservative", "neutral", "aggressive"])

    def test_exact_calc_weights_and_formulas(self):
        w = load_item_weights(str(default_weights_path()))
        self.assertEqual(len(w["mid"]), 355)
        self.assertEqual(len(w["vip"]), 355)
        self.assertAlmostEqual(float(red_count_weight(np.array([0, 1, 2, 3]))[2]), 1.21, places=6)
        self.assertAlmostEqual(float(red_count_weight(np.array([3]))[0]), 1.21, places=6)
        self.assertAlmostEqual(float(value_weight(np.array([3_000_000.0]), 50000)[0]), 1.0, places=6)
        self.assertLess(float(value_weight(np.array([200_000.0]), 50000)[0]), 0.5)
        self.assertAlmostEqual(float(tail_weight(np.array([8_000_000.0]), 50000)[0]), 1.0, places=6)
        self.assertAlmostEqual(float(tail_weight(np.array([8_800_000.0]), 50000)[0]), 0.25, places=6)

        vals = np.linspace(1_500_000.0, 5_500_000.0, 400)
        ws = np.full_like(vals, 1.0 / vals.size)
        tilted = final_value_weights(vals, ws, confirmed=500_000.0)
        self.assertAlmostEqual(float(tilted.sum()), 1.0, places=6)
        self.assertLess(float(tilted @ vals), float(ws @ vals))
        self.assertGreaterEqual(1.0 / float(tilted @ tilted), 16.0 - 1e-6)
        unchanged = final_value_weights(vals, ws, confirmed=6_000_000.0)
        np.testing.assert_allclose(unchanged, ws)

    def test_exact_calc_engine_end_to_end_and_role_clues(self):
        engine = ValuationEngine(
            self.items, lambda: iter(()), strategies=self.strategies, strategy_id="exact_calc"
        )
        state = {
            "stage": "final_bid",
            "round_num": 3,
            "spent": 20000,
            "board": {
                "items": [
                    {"r": 0, "c": 0, "w": 2, "h": 2, "cells": 4, "rarity": "C", "dashed": False},
                    {"r": 0, "c": 2, "w": 2, "h": 2, "cells": 4, "rarity": "B", "dashed": False},
                    {"r": 0, "c": 4, "w": 2, "h": 2, "cells": 4, "rarity": "A", "dashed": False},
                    {"r": 2, "c": 0, "w": 2, "h": 2, "cells": 4, "rarity": "S", "dashed": False},
                ],
                "revealed_cells": 16,
                "unknown_cells": 104,
            },
        }
        clues = ["所有Z级藏品的总数量为1件。", "所有S级藏品的总数量为5件。"]
        r_cons = engine.evaluate_board(state, clues, agent_mode="miyabi", max_round=3, tier="vip", risk_mode="conservative")
        r_neu = engine.evaluate_board(state, clues, agent_mode="miyabi", max_round=3, tier="vip", risk_mode="neutral")
        r_agg = engine.evaluate_board(state, clues, agent_mode="miyabi", max_round=3, tier="vip", risk_mode="aggressive")
        r_agg2 = engine.evaluate_board(state, clues, agent_mode="miyabi", max_round=3, tier="vip", risk_mode="aggressive")
        # Deterministic evaluation
        self.assertEqual(r_agg["ev_total"], r_agg2["ev_total"])
        self.assertEqual(r_agg["max_bid"], r_agg2["max_bid"])
        self.assertEqual(r_agg["strategy_id"], "exact_calc")
        # Style monotonicity: conservative <= neutral <= aggressive
        self.assertLessEqual(r_cons["raw_cap"], r_neu["raw_cap"])
        self.assertLessEqual(r_neu["raw_cap"], r_agg["raw_cap"])
        # Neutral cap == ev_total - invested (entry_fee + spent)
        self.assertAlmostEqual(r_neu["raw_cap"], max(0.0, r_neu["ev_total"] - (100000 + 20000)), delta=1.0)
        # Recovery price > ev_total
        dc = r_agg["dark_components"]
        self.assertGreater(dc["recovery_price"], r_agg["ev_total"])

        # Role-aware clue adjustment: known_count == 0 -> 0, known_count > 0 boosts 总价值
        ev_z0 = {"eff_round": 3, "facts": {"rarity_count": {"Z": 0, "S": 5}}}
        sc0, _ = role_clue_score_adjust("显示所有Z级藏品的总价值。", 80.0, "Z总价", "miyabi", ev_z0)
        self.assertEqual(sc0, 0.0)
        sc_boost, _ = role_clue_score_adjust("显示所有S级藏品的总价值。", 60.0, "S总价", "miyabi", ev_z0)
        self.assertEqual(sc_boost, 83.0)
        sc_ng, _ = role_clue_score_adjust("显示收藏纪念类藏品的轮廓。", 40.0, "轮廓", "nangong_yu", ev_z0)
        self.assertEqual(sc_ng, 0.0)

    def test_miyabi_r3_survives_dark_cell_gap_constraints(self):
        """雅 R3+ 会把暗格交给 miyabi_gaps，缺坐标时既不能抛错也不能凭空加约束。"""
        engine = ValuationEngine(
            self.items, lambda: iter(()), strategies=self.strategies, strategy_id="exact_calc"
        )
        items = [
            {"r": 0, "c": 0, "w": 1, "h": 1, "cells": 1, "rarity": "S", "dashed": False},
            {"r": 0, "c": 2, "w": 1, "h": 1, "cells": 1, "rarity": "A", "dashed": False},
        ]
        base = {
            "stage": "final_bid",
            "round_num": 3,
            "board": {"items": items, "revealed_cells": 2, "unknown_cells": 118},
        }
        with_dark = {
            "stage": "final_bid",
            "round_num": 3,
            "board": {
                "items": items,
                "revealed_cells": 2,
                "unknown_cells": 118,
                "dark_cells": [[r, c] for r in range(1, 10) for c in range(12)],
            },
        }
        clues = ["所有S级藏品的总数量为2件。", "所有Z级藏品的总数量为1件。"]
        plain = engine.evaluate_board(base, clues, agent_mode="miyabi", max_round=3, tier="mid")
        dark = engine.evaluate_board(with_dark, clues, agent_mode="miyabi", max_round=3, tier="mid")
        self.assertGreater(plain["ev_total"], 0)
        self.assertGreater(dark["ev_total"], 0)
        # 暗格坐标只影响缺口约束，不应把估值压成 0 或抛出异常
        self.assertLess(abs(dark["ev_total"] - plain["ev_total"]), plain["ev_total"])


if __name__ == "__main__":
    unittest.main()

import unittest

from auction_advisor.catalog import CatalogItem
from auction_advisor.strategies import DEFAULT_STRATEGY_ID, default_strategy_profile
from auction_advisor.valuation import ValuationEngine


class DarkValueTests(unittest.TestCase):
    def setUp(self):
        # 固定用内置兜底参数（2026-12-05 原版规则），避免断言随策略文件调整而漂移
        self.engine = ValuationEngine([
            CatalogItem(1, "A", "工业物资", 70000, 1, 2),
            CatalogItem(2, "S", "工业物资", 315000, 1, 3),
            CatalogItem(3, "Z", "工业物资", 885000, 1, 3),
        ], lambda: iter(()), strategies={DEFAULT_STRATEGY_ID: default_strategy_profile()})
        self.state = {
            "stage": "final_bid", "round_num": 5,
            "board": {"items": [], "unknown_cells": 120, "revealed_cells": 0},
        }

    def test_no_z_clue_changes_residual_price_without_rewriting_occupancy(self):
        clues = ["本场藏品的最高品质为S。"]
        baseline = self.engine.evaluate_board(self.state, clues, max_round=2)
        self.assertEqual(baseline["dark_components"]["policy"], "legacy")
        for round_num, grades, value in ((2, ["A", "S"], 62333), (3, ["S"], 105000)):
            with self.subTest(round_num=round_num):
                legacy = self.engine.evaluate_board(self.state, clues, max_round=round_num)
                revised = self.engine.evaluate_board(
                    self.state, clues, max_round=round_num, conditional_dark_value=True,
                )
                dark = revised["dark_components"]
                self.assertEqual(dark["priced_rarities"], grades)
                self.assertEqual(dark["residual_cell_value"], value)
                self.assertEqual(dark["residual_cells"], legacy["dark_components"]["residual_cells"])

    def test_known_s_total_is_not_priced_again_as_residual_s(self):
        revised = self.engine.evaluate_board(
            self.state, ["本场藏品的最高品质为S。", "所有S级藏品的总价值为315000"],
            max_round=2, conditional_dark_value=True,
        )
        self.assertEqual(revised["dark_components"]["priced_rarities"], ["A"])
        self.assertEqual(revised["dark_components"]["clue_value"], 315000)

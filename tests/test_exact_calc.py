"""使用固定测试集回归校验 calc_exact 估值与报价引擎。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if TOOLS_DIR.is_dir():
    sys.path.insert(0, str(TOOLS_DIR))

try:
    import verify_exact_calc  # noqa: E402
except ImportError:
    verify_exact_calc = None


class KitFixtureTest(unittest.TestCase):
    @unittest.skipIf(verify_exact_calc is None, "tools/verify_exact_calc.py not available")
    def test_port_matches_original_decisions(self):
        report = verify_exact_calc.verify(include_solve=False)
        failures = "\n".join(
            f"{case_id}: " + " | ".join(diffs[:4]) for case_id, diffs in report["failed"]
        )
        self.assertEqual(report["failed"], [], msg=failures)
        self.assertGreaterEqual(report["matched"], 49)

    @unittest.skipIf(verify_exact_calc is None, "tools/verify_exact_calc.py not available")
    def test_tail_tilt_applies_without_closed_category(self):
        """在没有任何品类被线索闭合时，仍按预测值压高尾。"""
        case = {
            "id": "tail_tilt",
            "mode": "estimate",
            "args": {
                "state": {
                    "stats": [{"scope": "Z", "kind": "件数", "value": 2}],
                    "marks": [],
                    "rows": 8,
                    "entry": 50000,
                    "reference": None,
                    "turn": 0,
                    "role": "",
                },
                "distribution": True,
            },
        }
        got = verify_exact_calc.evaluate_case(case)
        self.assertEqual(got["caption"], "线索可行范围")
        # 同输入期望均值为 5,059,640；未做尾部倾斜会偏到 5,391,034。
        self.assertEqual(got["distribution"]["mean"], 5_059_640)

    def test_grid_candidate_weights_unpacks_values_and_mass(self):
        """grid_totals 命中时正确解包 grid_candidate_weights 返回的 (values, mass)。"""
        from unittest.mock import patch
        from auction_advisor.catalog import load_catalog
        from auction_advisor.strategies import default_strategies_dir, load_strategies
        from auction_advisor.valuation import ValuationEngine

        items = load_catalog(ROOT / "assets" / "catalog" / "items.csv")
        strategies = load_strategies(default_strategies_dir())
        engine = ValuationEngine(
            items, lambda: iter(()), strategies=strategies, strategy_id="exact_calc"
        )
        state = {
            "stage": "buy",
            "round_num": 3,
            "board": {"items": [], "unknown_cells": 120, "revealed_cells": 0, "dark_cells": []},
        }
        # 构造 len(pairs) == 2 的场景（含重复总价与不同总价两种）
        for fake_pairs in (((80, 4_000_000), (81, 4_000_000)), ((80, 4_000_000), (81, 4_050_000))):
            with patch("auction_advisor.calc_exact.calculator_model.grid_totals", return_value=fake_pairs):
                ev = engine.evaluate_board(state, ["所有藏品占格每格的均价为50,000"], tier="vip")
            self.assertIsNotNone(ev)
            self.assertGreater(ev["ev_total"], 0)


if __name__ == "__main__":
    unittest.main()

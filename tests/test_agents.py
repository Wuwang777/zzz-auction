import unittest
from pathlib import Path

from auction_advisor import settings as build_config
from auction_advisor.agents import AGENT_NAMES, AGENT_SKILL_IDS, identify_agent, read_skill_evidence
from auction_advisor.exact_calc_engine import role_clue_score_adjust
from auction_advisor.catalog import load_catalog
from auction_advisor.clues import normalize_clue_text, score_clue
from auction_advisor.vision.merge import MatchSession
from auction_advisor.strategies import default_strategies_dir, load_strategies
from auction_advisor.valuation import ValuationEngine


ROOT = Path(__file__).resolve().parents[1]


class AgentStrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(ROOT / "assets" / "catalog" / "items.csv")
        cls.strategies = load_strategies(default_strategies_dir())

    def setUp(self):
        self.engine = ValuationEngine(
            self.catalog, lambda: iter(()), strategies=self.strategies, strategy_id="1207"
        )
        self.clone_engine = ValuationEngine(
            self.catalog, lambda: iter(()), strategies=self.strategies, strategy_id="exact_calc"
        )

    def test_full_12_agent_roster_and_vip_unlocked(self):
        self.assertFalse(build_config.MID_ONLY)
        expected_agents = {
            "miyabi", "nangong_yu", "wanzhou", "remiel", "kafka", "ellen",
            "ye_shunguang", "nicole", "vivian", "pelois", "severian", "fioni",
        }
        self.assertEqual(set(AGENT_NAMES.keys()), expected_agents)
        self.assertEqual(set(AGENT_SKILL_IDS.keys()), expected_agents)
        self.assertEqual(set(AGENT_SKILL_IDS.values()), set(range(1, 13)))

        self.assertEqual(identify_agent("当前选用 星见雅"), "miyabi")
        self.assertEqual(identify_agent("贵重检测：第1回合开始时，显示珠宝饰品类与收藏纪念类全部藏品的轮廓"), "nangong_yu")
        self.assertEqual(identify_agent("挽昼 高阶线索 只会刷新4星及以上品质的线索"), "wanzhou")
        self.assertEqual(identify_agent("蕾米埃尔 品质全显 第4回合开始时显示全部藏品的品质"), "remiel")
        self.assertEqual(identify_agent("卡芙卡 Z级检测"), "kafka")
        self.assertEqual(identify_agent("艾莲 收藏揭示"), "ellen")
        self.assertEqual(identify_agent("当前选用 叶 瞬 光"), "ye_shunguang")
        self.assertEqual(identify_agent("妮可 轮廓透视"), "nicole")
        self.assertEqual(identify_agent("薇薇安 线索窃取"), "vivian")
        self.assertEqual(identify_agent("佩洛伊斯 免费线索"), "pelois")
        self.assertEqual(identify_agent("赛维里安 额外揭示"), "severian")
        self.assertEqual(identify_agent("菲欧妮 额外线索"), "fioni")

    def test_vip_tier_supported_across_strategies(self):
        board = {
            "items": [
                {"r": 0, "c": 0, "w": 2, "h": 2, "cells": 4, "rarity": "S", "dashed": False},
                {"r": 0, "c": 2, "w": 2, "h": 2, "cells": 4, "rarity": "A", "dashed": False},
            ],
            "revealed_cells": 8,
            "unknown_cells": 112,
        }
        vip_state = {
            "stage": "final_bid",
            "round_num": 3,
            "lobby_tier": "vip",
            "bid_step": 500000,
            "board": board,
            "bids": [1100000],
        }
        for sid in ("1207", "exact_calc"):
            eng = ValuationEngine(self.catalog, lambda: iter(()), strategies=self.strategies, strategy_id=sid)
            ev = eng.evaluate_board(vip_state, [], agent_mode="miyabi", max_round=3, tier="vip", risk_mode="aggressive")
            self.assertIsNotNone(ev)
            self.assertEqual(ev["tier"], "vip")
            self.assertEqual(ev["tier_name"], "富豪场")
            adv = eng.advise(vip_state, [], agent_mode="miyabi", max_round=3, tier="vip", risk_mode="aggressive")
            self.assertNotIn("仅支持「新贵场」", adv["headline"])
            self.assertIsNotNone(adv["ev"])

    def test_all_12_role_skill_rules(self):
        # 1. Side-channel skill evidence parsing
        ev_k = read_skill_evidence("kafka", ["Z级检测：Z级藏品数量为0件"])
        self.assertEqual(ev_k["z_count"], 0)
        ev_e = read_skill_evidence("ellen", ["收藏揭示：收藏纪念类藏品总数量为3件"])
        self.assertEqual(ev_e["collection_count"], 3)
        ev_y = read_skill_evidence("ye_shunguang", ["品类揭示：已揭示战术装备类藏品"])
        self.assertEqual(ev_y["revealed_cats"], ["战术装备"])
        ev_n = read_skill_evidence("nicole", ["轮廓透视：已揭示音像文件类藏品"])
        self.assertEqual(ev_n["revealed_rc_cats"], ["音像文件"])

        # 2. Remiel R4+: zero unseen dark items & pure quality clues -> 0
        board_r4 = {
            "items": [
                {"r": 0, "c": 0, "w": 1, "h": 1, "cells": 1, "rarity": "S", "dashed": True},
                {"r": 0, "c": 2, "w": 1, "h": 1, "cells": 1, "rarity": "A", "dashed": True},
            ],
            "revealed_cells": 2,
            "unknown_cells": 118,
        }
        state_r4 = {"stage": "final_bid", "round_num": 4, "board": board_r4}
        ev_rem = self.clone_engine.evaluate_board(state_r4, [], agent_mode="remiel", max_round=4, tier="mid")
        self.assertEqual(ev_rem["eff_unknown"], 0.0)
        sc_q, _ = role_clue_score_adjust("随机显示3件藏品的品质。", 55.0, "品质", "remiel", ev_rem)
        self.assertEqual(sc_q, 0.0)

        # 3. Ellen: collection_count == 0 -> skip; > 0 -> boost 总价值; R2+ skip pure 收藏纪念 outline
        ev_e0 = {"eff_round": 2, "facts": {"rarity_count": {}, "cat_count": {"收藏纪念": 0}}}
        self.assertEqual(role_clue_score_adjust("收藏纪念类藏品的总价值为？", 65.0, "总价", "ellen", ev_e0)[0], 0.0)
        ev_e3 = {"eff_round": 2, "facts": {"rarity_count": {}, "cat_count": {"收藏纪念": 3}}}
        self.assertEqual(role_clue_score_adjust("收藏纪念类藏品的总价值为？", 65.0, "总价", "ellen", ev_e3)[0], 88.0)
        self.assertEqual(role_clue_score_adjust("显示收藏纪念类藏品的轮廓。", 40.0, "轮廓", "ellen", ev_e3)[0], 0.0)

        # 4. Severian: clue_bid adds +2 complete-item bonus over ordinary agent
        cap_sev = self.clone_engine.clue_max_bid(
            60.0, tier="mid", ev_total=3500000, spent=0, agent_mode="severian",
            clue_text="随机显示2件藏品的品质。", uncertainty=0.35, is_clue_bid=True,
        )
        cap_gen = self.clone_engine.clue_max_bid(
            60.0, tier="mid", ev_total=3500000, spent=0, agent_mode="vivian",
            clue_text="随机显示2件藏品的品质。", uncertainty=0.35, is_clue_bid=True,
        )
        self.assertGreater(cap_sev, cap_gen)

        # 5. Pelois: free purchase (price=0) buys any positive-score clue
        buy_state = {
            "stage": "buy",
            "round_num": 1,
            "spent": 0,
            "board": board_r4,
            "clues": [{"text": "随机显示1件藏品的轮廓。", "price": 0, "bought": False}],
        }
        adv_pel = self.clone_engine.advise(buy_state, [], agent_mode="pelois", max_round=1, tier="mid")
        self.assertIn("建议买第 1 条", adv_pel["headline"])

    def test_nangong_locks_precious_outlines_and_excludes_dark_cells(self):
        board = {
            "items": [
                {"r": 0, "c": 0, "w": 3, "h": 2, "cells": 6, "rarity": "U", "dashed": False, "category": None},
            ],
            "revealed_cells": 6,
            "unknown_cells": 114,
        }
        state = {"stage": "final_bid", "round_num": 1, "board": board}
        ng = self.engine.evaluate_board(state, agent_mode="nangong_yu", max_round=1)
        wz = self.engine.evaluate_board(state, agent_mode="wanzhou", max_round=1)
        self.assertGreater(ng["ev_revealed"], wz["ev_revealed"] + 500000)
        self.assertLess(
            ng["dark_components"]["residual_cell_value"],
            wz["dark_components"]["residual_cell_value"],
        )
        self.assertEqual(score_clue("显示收藏纪念类藏品的轮廓", "nangong_yu", ng)[0], 0)
        self.assertEqual(score_clue("显示珠宝饰品类藏品的轮廓", "nangong_yu", ng)[0], 0)
        self.assertGreater(
            score_clue("收藏纪念类藏品的总价值为？", "nangong_yu", ng)[0],
            score_clue("收藏纪念类藏品的总价值为？", "miyabi", ng)[0],
        )

    def test_wanzhou_clue_auction_discount_and_lock_boost(self):
        cap_wz_mid = self.engine.clue_max_bid(60, tier="mid", ev_total=3400000, agent_mode="wanzhou")
        cap_my_mid = self.engine.clue_max_bid(60, tier="mid", ev_total=3400000, agent_mode="miyabi")
        self.assertLess(cap_wz_mid, cap_my_mid)

        cap_wz_hi = self.engine.clue_max_bid(115, tier="mid", ev_total=3400000, agent_mode="wanzhou")
        cap_my_hi = self.engine.clue_max_bid(115, tier="mid", ev_total=3400000, agent_mode="miyabi")
        self.assertEqual(cap_wz_hi, cap_my_hi)

        self.assertEqual(
            normalize_clue_text("口个人线索：随机显示1件最高品质藏品的轮廓。"),
            "随机显示1件最高品质藏品的轮廓",
        )

    def test_lobby_ocr_accepts_all_agents_without_blocking(self):
        session = MatchSession(None, None, None)
        session.agent_fallback = "wanzhou"
        for agent in AGENT_NAMES:
            session.update_flow_flags({"stage": "lobby", "lobby_agent": agent, "lobby_tier": "vip"})
            self.assertFalse(session.unsupported_agent_latched)
            session._start_new_match()
            self.assertEqual(session.agent_mode, agent)


if __name__ == "__main__":
    unittest.main()

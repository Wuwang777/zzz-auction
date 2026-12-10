from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from auction_advisor.action_hints import (
    resolve_action_hints,
)
from auction_advisor.resources import load_resources
from auction_advisor.valuation import ValuationEngine


class OverlayTests(TestCase):
    def test_resolve_action_hints_for_all_core_stages(self):
        # Lobby: agent switch, tier switch, match click
        h = resolve_action_hints("lobby", {}, {"headline": "🚫 本测试版仅支持代理人「星见雅」！"})
        self.assertEqual([x.key for x in h], ["lobby_agent"])

        h = resolve_action_hints("lobby", {}, {"headline": "🚫 本测试版仅支持「新贵场」，不支持富豪场！"})
        self.assertEqual([x.key for x in h], ["lobby_mid_tier"])

        h = resolve_action_hints("lobby", {"lobby_tier": "low"}, {"headline": "👉 请点击右下角「匹配」开始对局"})
        self.assertEqual([x.key for x in h], ["lobby_mid_tier"])

        h = resolve_action_hints("lobby", {"lobby_tier": "mid"}, {"headline": "👉 请点击右下角「匹配」开始对局"})
        self.assertEqual([x.key for x in h], ["lobby_match"])

        h = resolve_action_hints("lobby", {"lobby_tier": "mid"}, {"headline": "🔄 请切换至「富豪场」"})
        self.assertEqual([x.key for x in h], ["lobby_vip_tier"])

        h = resolve_action_hints("lobby", {"lobby_tier": "vip"}, {"headline": "🔄 请切换至「新贵场」"})
        self.assertEqual([x.key for x in h], ["lobby_mid_tier"])

        # Match found: highlight ready button only when not yet ready and nobody declined
        h = resolve_action_hints(
            "match_found",
            {"self_ready": False, "any_declined": False},
            {"headline": "🔔 匹配成功！请点击下方「准备」确认入场"},
        )
        self.assertEqual([x.key for x in h], ["match_ready"])

        h = resolve_action_hints(
            "match_found",
            {"self_ready": True, "any_declined": False},
            {"headline": "✅ 已确认准备，等待其他玩家确认…"},
        )
        self.assertEqual(h, ())

        h = resolve_action_hints(
            "match_found",
            {"self_ready": False, "any_declined": True},
            {"headline": "⚠️ 有玩家点击了拒绝，即将退回大厅重排…"},
        )
        self.assertEqual(h, ())

        # Clue log modal: switch to record tab or close
        h = resolve_action_hints("clue_log", {"log_on_table_tab": True}, {"headline": "👉 当前在表格页 → 请点左上方「记录」页签让我读线索"})
        self.assertEqual([x.key for x in h], ["clue_log_record_tab"])

        h = resolve_action_hints("clue_log", {"log_on_table_tab": False}, {"headline": "✅ 已记录全部 4 条线索！请点右上角「✕」返回"})
        self.assertEqual([x.key for x in h], ["clue_log_close"])

        # Buy stage: buy slot 2, unsynced clues, continue
        h = resolve_action_hints("buy", {}, {"headline": "🛒 建议买第 2 条 (3,000) (高性价比)"})
        self.assertEqual([x.key for x in h], ["buy_slot_2"])

        h = resolve_action_hints("buy", {}, {"headline": "📋 上轮拍得竞拍线索 → 请点下方「线索」同步数值后再继续"})
        self.assertEqual([x.key for x in h], ["clues_with_continue"])

        h = resolve_action_hints("buy", {"can_continue": True}, {"headline": "✅ 本轮已买线索 → 请点右下角「继续」"})
        self.assertEqual([x.key for x in h], ["continue_btn"])

        # Clue bid stage: primary bid button + secondary price highlight
        h = resolve_action_hints("clue_bid", {}, {"headline": "🔨 选 选项3 -> 上限8500"})
        self.assertEqual([x.key for x in h], ["bid_slot_3", "bid_price_3"])
        self.assertFalse(h[0].secondary)
        self.assertTrue(h[1].secondary)

        # Public & rush stages
        h = resolve_action_hints("public", {"can_continue": True}, {"headline": "✅ 公共线索已自动读取 → 请点右下角「继续」"})
        self.assertEqual([x.key for x in h], ["continue_btn"])

        h = resolve_action_hints("rush", {}, {"headline": "📋 刚拍得竞拍线索 → 请点下方「线索」同步数值"})
        self.assertEqual([x.key for x in h], ["clues_solo"])

        # Final bid: follow highlights min bid, hold (>5s) / fold / leading highlights nothing
        h = resolve_action_hints("final_bid", {"timer": 5}, {"headline": "⚡ 最后5s！可跟到 175万 (上限 250万)"})
        self.assertEqual([x.key for x in h], ["final_min_bid"])

        h = resolve_action_hints("final_bid", {"timer": 12}, {"headline": "⏳ 暂不出价(剩12s，≤5s再出价) | 计划跟到 175万 (上限 250万)"})
        self.assertEqual(h, ())

        h = resolve_action_hints("final_bid", {}, {"headline": "🛑 放弃！下口 275万 > 上限 200万（等分25%）"})
        self.assertEqual(h, ())

        h = resolve_action_hints("final_bid", {}, {"headline": "👑 已领先 (200万) | 上限 250万"})
        self.assertEqual(h, ())

        advice = {"headline": "🏁 本局 +2.2万 | 真值 322.9万 → 请点下方「下一步」"}
        self.assertEqual(resolve_action_hints("settle", {}, advice, {"settle_saved": True, "settle_can_continue": False}), ())
        h = resolve_action_hints("settle", {}, advice, {"settle_can_continue": True})
        self.assertEqual([x.key for x in h], ["settle_next"])

    def test_final_bid_only_recommends_bidding_at_or_below_5_seconds(self):
        resources = load_resources(Path("assets"))
        eng = ValuationEngine(resources.items, lambda: ())
        base_state = {
            "stage": "final_bid",
            "bid_step": 250000,
            "bids": [250000],
            "is_leading": False,
            "final_can_raise": True,
            "board": {"items": [], "revealed_cells": 0, "unknown_cells": 120},
        }
        # > 5s or unknown -> hold, no overlay
        for t in (20, 6, None):
            st = dict(base_state, timer=t)
            adv = eng.advise(st, [], agent_mode="miyabi", tier="mid")
            self.assertIn("暂不出价", adv["headline"])
            self.assertEqual(resolve_action_hints("final_bid", st, adv), ())

        # <= 5s -> actionable bid + overlay highlights final_min_bid
        for t in (5, 3, 1):
            st = dict(base_state, timer=t)
            adv = eng.advise(st, [], agent_mode="miyabi", tier="mid")
            self.assertIn("可跟到", adv["headline"])
            self.assertNotIn("暂不出价", adv["headline"])
            hints = resolve_action_hints("final_bid", st, adv)
            self.assertEqual([x.key for x in hints], ["final_min_bid"])

        # The screenshot still says 6s, but OCR took long enough to enter the 5s window.
        st = dict(base_state, timer=6)
        with patch("auction_advisor.valuation.monotonic", return_value=101.2):
            adv = eng.advise(st, [], ui_ctx={"final_bid_captured_at": 100.0})
        hints = resolve_action_hints("final_bid", st, adv)
        self.assertEqual([hint.key for hint in hints], ["final_min_bid"])
        self.assertIn("最后5s", hints[0].label)

    def test_lobby_tier_recommendation_follows_strategy(self):
        from auction_advisor.catalog import load_catalog
        from auction_advisor.strategies import default_strategies_dir, load_strategies

        root = Path(__file__).resolve().parent.parent
        items = load_catalog(root / "assets" / "catalog" / "items.csv")
        strategies = load_strategies(default_strategies_dir())

        # 新贵场策略（1207）：在 low / vip 时推荐切新贵场，在 mid 时推荐匹配
        mid_eng = ValuationEngine(items, lambda: iter(()), strategies=strategies, strategy_id="1207")
        for cur, expected_key in (("low", "lobby_mid_tier"), ("vip", "lobby_mid_tier"), ("mid", "lobby_match")):
            st = {"stage": "lobby", "lobby_tier": cur}
            adv = mid_eng.advise(st, [], agent_mode="miyabi", tier=cur if cur in ("mid", "vip") else "mid")
            hints = resolve_action_hints("lobby", st, adv)
            self.assertEqual([x.key for x in hints], [expected_key], f"1207 @ {cur}")

        # 富豪场策略（exact_calc）：在 low / mid 时推荐切富豪场，在 vip 时推荐匹配
        vip_eng = ValuationEngine(items, lambda: iter(()), strategies=strategies, strategy_id="exact_calc")
        for cur, expected_key in (("low", "lobby_vip_tier"), ("mid", "lobby_vip_tier"), ("vip", "lobby_match")):
            st = {"stage": "lobby", "lobby_tier": cur}
            adv = vip_eng.advise(st, [], agent_mode="ye_shunguang", tier=cur if cur in ("mid", "vip") else "vip")
            hints = resolve_action_hints("lobby", st, adv)
            self.assertEqual([x.key for x in hints], [expected_key], f"exact_calc @ {cur}")

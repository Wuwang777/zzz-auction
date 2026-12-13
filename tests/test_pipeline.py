"""编排层等价性：pipeline 的输出必须与「直接问引擎 + 解析动作」逐字段一致。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from auction_advisor.action_hints import resolve_action_hints
from auction_advisor.catalog import load_catalog
from auction_advisor.events import ScanSettings
from auction_advisor.contracts import Action, Decision
from auction_advisor.pipeline import FramePipeline
from auction_advisor.storage import MatchStore
from auction_advisor.strategies import default_strategies_dir, load_strategies
from auction_advisor.valuation import ValuationEngine
from auction_advisor.vision.merge import MatchSession


class StubSession:
    """只实现 pipeline 会碰到的会话接口，用于隔离编排逻辑。"""

    def __init__(self):
        self.tier = "mid"
        self.agent_fallback = "miyabi"
        self.lobby_agent = None
        self.agent_mode = "miyabi"
        self.unsupported_agent_latched = False
        self.vip_latched = False
        self.was_declined = False
        self.decline_reason = None
        self.entering_room = False
        self.unsynced_bid_clue = False
        self.settle_saved = False
        self.active = True
        self.last_board_state = None
        self.last_flushed_pnl = None
        self.last_flushed_ev = None
        self.max_round_seen = 3
        self.clues_seen = ()
        self.clue_bids_seen = ()
        self.max_spent_seen = 0
        self.max_bid_seen = 0
        self.match_id = "stub"
        self.text_clues = []
        self.recorded = None

    def collect_text_clues(self, state):
        return list(self.text_clues)

    def estimate_timer(self, state, now_ts=None):
        return state.get("timer")

    def agent_skill(self, state, agent):
        return None

    def is_public_synced(self, state):
        return False

    def update(self, img, state, advice):
        return None

    def record_valuation(self, state, advice, hints, risk_mode, timer, *, final_bid_seconds):
        self.recorded = (state, advice, hints, risk_mode, timer)


class PipelineEquivalenceTests(unittest.TestCase):
    def test_buy_waits_for_full_offers_and_stable_skip_but_not_purchase(self):
        engine = self._engine("exact_calc")
        session = StubSession()
        pipeline = FramePipeline(session, engine)
        cards = [dict(text="", price=None, bought=False) for _ in range(3)]
        state = dict(self._state(), stage="buy", clues=cards, round_num=1, buy_continue_visible=True)

        def frame(ts, key="continue_btn"):
            pipeline.solver.solve = lambda *_: Decision(
                headline=key, actions=(Action(key),), stage="buy",
            )
            update = pipeline.process(None, state, "buy", {"hwnd": 1}, ts, "cpu",
                                      ScanSettings(), captured_at=ts)
            return [h.key for h in update.action_hints]

        self.assertEqual(frame(10), [])
        cards[0].update(text="第一条", price=8000)
        self.assertEqual(frame(10.2, "buy_slot_1"), [])
        cards[1].update(text="第二条", price=6000)
        cards[2].update(text="第三条", price=6000)
        self.assertEqual(frame(10.55, "buy_slot_3"), ["buy_slot_3"])
        self.assertEqual(frame(11), [])
        self.assertEqual(frame(11.2), [])
        cards[0]["price"] = 0
        self.assertEqual(frame(12), [])
        self.assertEqual(frame(12.9), ["continue_btn"])
        state["round_num"] = 2
        self.assertEqual(frame(13), [])
        cards[2].update(bought=True, price=None)
        self.assertEqual(frame(13.3), ["continue_btn"])
        state["buy_continue_visible"] = False
        self.assertEqual(frame(13.7), [])

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent.parent
        cls.items = load_catalog(root / "assets" / "catalog" / "items.csv")
        cls.strategies = load_strategies(default_strategies_dir())

    def _engine(self, strategy_id):
        return ValuationEngine(
            self.items, lambda: iter(()), strategies=self.strategies, strategy_id=strategy_id
        )

    def _state(self):
        return {
            "stage": "final_bid",
            "round_num": 4,
            "board": {
                "items": [
                    {"r": 0, "c": 0, "w": 2, "h": 2, "cells": 4, "rarity": "A", "dashed": False},
                    {"r": 4, "c": 6, "w": 1, "h": 1, "cells": 1, "rarity": "S", "dashed": True},
                ],
                "revealed_cells": 5,
                "unknown_cells": 115,
            },
            "bids": [1_750_000],
            "timer": 5,
            "est_low": 3_000_000,
            "est_high": 4_000_000,
            "spent": 0,
            "clues": [{"quality": "S", "count": 2, "cells": 4, "avg": 315000, "scope": "all"}],
            "clue_bids": [],
            "my_bid": 0,
            "can_continue": True,
        }

    def test_pipeline_matches_direct_engine_call(self):
        for strategy_id in ("1207", "exact_calc"):
            engine = self._engine(strategy_id)
            session = StubSession()
            pipeline = FramePipeline(session, engine)
            state = self._state()
            before = deepcopy(state)
            update = pipeline.process(
                np.zeros((720, 1280, 3), dtype=np.uint8),
                state,
                "final_bid",
                {"hwnd": 1, "left": 0, "top": 0, "width": 1280, "height": 720},
                0.0,
                "cpu",
                ScanSettings(),
                captured_in_foreground=False,
            )
            with self.subTest(strategy=strategy_id):
                # 编排层只允许补 agent_skill，不得改写视觉维护的其它字段
                after = deepcopy(state)
                after.pop("agent_skill", None)
                expected = deepcopy(before)
                expected.pop("agent_skill", None)
                self.assertEqual(expected, after)
                advice = engine.advise(
                    dict(before),
                    [],
                    agent_mode="miyabi",
                    max_round=4,
                    tier="mid",
                    ui_ctx={},
                    risk_mode="conservative",
                )
                self.assertEqual(update.head, advice["headline"])
                self.assertEqual(update.detail, advice["detail"])
                self.assertEqual(update.color, advice["color"])
                self.assertEqual(
                    [h.key for h in update.action_hints],
                    [h.key for h in resolve_action_hints("final_bid", before, advice, {})],
                )
                self.assertIsNotNone(session.recorded)

    def test_final_bid_hint_follows_configured_window(self):
        pipeline = FramePipeline(StubSession(), self._engine("1207"))
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        rect = {"hwnd": 1, "left": 0, "top": 0, "width": 1280, "height": 720}

        for seconds in (1, 3, 5):
            with self.subTest(seconds=seconds):
                options = ScanSettings(final_bid_seconds=seconds)
                waiting = pipeline.process(
                    image, dict(self._state(), timer=seconds + 1), "final_bid", rect, 0.0, "cpu", options,
                )
                self.assertIn(f"≤{seconds}s再出价", waiting.head)
                self.assertEqual(waiting.action_hints, ())
                ready = pipeline.process(
                    image, dict(self._state(), timer=seconds), "final_bid", rect, 0.0, "cpu", options,
                )
                self.assertEqual(ready.final_bid_seconds, seconds)
                self.assertIn(f"最后{seconds}s", ready.head)
                self.assertEqual([hint.key for hint in ready.action_hints], ["final_min_bid"])

    def test_settlement_hint_uses_capture_timestamps(self):
        with TemporaryDirectory() as path:
            session = MatchSession(MatchStore(Path(path)), lambda _: None,
                                   lambda image, value: {"status": "complete", "box_value": value})
            session.active = True
            session.match_id = "match_20261207_210351"
            pipeline = FramePipeline(session, self._engine("1207"))
            state = {"stage": "settle", "settle": {"box_value": 3_228_900}}
            rect = {"hwnd": 1, "left": 0, "top": 0, "width": 1280, "height": 720}

            def frame(at):
                return pipeline.process(None, dict(state), "settle", rect, at, "cpu", ScanSettings(), captured_at=at)

            for at in (10.0, 11.0, 12.0, 12.99):
                update = frame(at)
                self.assertFalse(update.action_hints)
                self.assertFalse(update.settle_can_continue)
            ready = frame(13.0)
            self.assertTrue(ready.settle_can_continue)
            self.assertEqual([hint.key for hint in ready.action_hints], ["settle_next"])

    def test_starting_on_settlement_can_continue_without_creating_a_match(self):
        with TemporaryDirectory() as path:
            store = MatchStore(Path(path))
            session = MatchSession(store, lambda _: self.fail("saved a duplicate match"), None)
            pipeline = FramePipeline(session, self._engine("1207"))
            state = {"stage": "settle", "settle": {"box_value": 4_872_300, "winner_cost": 6_733_000}}
            rect = {"hwnd": 1, "left": 0, "top": 0, "width": 1920, "height": 1080}

            def frame(at):
                return pipeline.process(None, dict(state), "settle", rect, at, "cpu", ScanSettings(), captured_at=at)

            for at in (10.0, 11.0, 12.0, 12.99):
                self.assertFalse(frame(at).action_hints)
            ready = frame(13.0)
            self.assertEqual([hint.key for hint in ready.action_hints], ["settle_next"])
            self.assertFalse(ready.settle_saved)
            self.assertFalse(ready.active)
            self.assertEqual(list(store.iter_matches()), [])

            state["settle"]["box_value"] += 50
            self.assertFalse(frame(13.3).action_hints)

if __name__ == "__main__":
    unittest.main()

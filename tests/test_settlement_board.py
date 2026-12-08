import json
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from auction_advisor.vision.merge import MatchSession
from auction_advisor.settlement_board import COLUMNS, ROWS_Y, SettlementBoardReader
from auction_advisor.storage import MatchStore
from auction_advisor.vision_features import ART_SZ, art_feature


class SettlementBoardTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (1920, 1080), (12, 12, 12))
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((COLUMNS[0], ROWS_Y[0], COLUMNS[2] - 2, ROWS_Y[1] - 2), fill="#409c65")
        draw.polygon(((909, 300), (960, 320), (939, 333)), fill="white")
        draw.rectangle((COLUMNS[2], ROWS_Y[0], COLUMNS[3] - 2, ROWS_Y[1] - 2), fill="#764cc0")
        draw.ellipse((996, 300, 1028, 332), fill="#d89c44")
        templates = {}
        for rarity, col, width, idx, price in (("C", 0, 2, 5, 100000), ("A", 2, 1, 6, 500000)):
            cx = (COLUMNS[col] + COLUMNS[col + width]) / 2
            cy = (ROWS_Y[0] + ROWS_Y[1]) / 2
            half = (ROWS_Y[1] - ROWS_Y[0]) * 0.85 / 2
            patch = self.image.crop((cx - half, cy - half, cx + half, cy + half))
            feature = art_feature(np.asarray(patch.resize((ART_SZ, ART_SZ))))
            templates[rarity, width, 1] = [{"idx": idx, "value": price, "type": "测试", "vec": feature}]
        self.reader = SettlementBoardReader(SimpleNamespace(cards=templates))

    def test_complete_board_contains_exact_locations_prices_and_empty_cells(self):
        board = self.reader.read(self.image, 600000)
        self.assertEqual(board["status"], "complete")
        self.assertEqual(board["grid"][0][:4], [1, 1, 2, None])
        self.assertEqual(board["items"][0]["positions"], [[0, 0], [0, 1]])
        self.assertEqual([item["exact_value"] for item in board["items"]], [100000, 500000])
        self.assertEqual(self.reader.read(self.image, 600050)["status"], "partial")

    def test_same_board_reuses_result_across_changes_outside_the_grid(self):
        read = self.reader._read_normalized
        with patch.object(self.reader, "_read_normalized", wraps=read) as analyze:
            first = self.reader.read(self.image, 600000)
            original_value = first["items"][0]["exact_value"]
            first["items"][0]["exact_value"] = 0
            self.image.putpixel((50, 50), (255, 255, 255))
            self.assertEqual(self.reader.read(self.image, 600000)["items"][0]["exact_value"], original_value)
            analyze.assert_called_once()
            self.image.putpixel((910, 310), (255, 255, 255))
            self.reader.read(self.image, 600000)
            self.reader.read(self.image, 600050)
            self.assertEqual(analyze.call_count, 3)

    def test_session_stores_settlement_board_separately_from_pre_auction(self):
        with TemporaryDirectory() as path:
            store = MatchStore(Path(path))
            updates = []
            session = MatchSession(store, updates.append, self.reader.read)
            session.active = True
            session.match_id = "match_20261207_210351"
            session.last_board_state = {"board": {"items": [], "unknown_cells": 120}}
            before_bid = {"stage": "final_bid", "bids": [250000]}
            advice = {"headline": "等待", "ev": {"ev_total": 600000}}
            session.record_valuation(before_bid, advice, (), "conservative", 8)
            session.record_valuation(before_bid, advice, (), "conservative", 7)
            session.record_valuation(before_bid, advice, (), "conservative", 5)
            before_bid["bids"].append(500000)
            session.record_valuation(before_bid, advice, (), "conservative", 4)
            frame = {"stage": "settle", "settle": {"box_value": 600000, "winner_cost": 700000}}
            for captured_at in (10.0, 11.0, 12.0):
                session.update(self.image, frame, {}, captured_at=captured_at)
            self.assertFalse(updates)
            session.update(self.image, frame, {}, captured_at=13.0)
            log_path = store.root / "20261207" / "210351_log.json"
            self.assertTrue(log_path.is_file())
            data = json.loads(log_path.read_text(encoding="utf-8"))
            self.assertEqual(data["pre_auction"], session.last_board_state)
            self.assertEqual(data["settled_board"]["status"], "complete")
            trace = data["valuation_trace"]
            self.assertEqual([event["timer"] for event in trace], [8, 5, 4])
            self.assertEqual([event["state"]["next_bid"] for event in trace], [500000, 500000, 750000])
            self.assertEqual(trace[0]["state"]["bids"], [250000])
            self.assertEqual(list(store.root.rglob("*.jpg")), [])
            self.assertEqual(list(store.root.rglob("*.png")), [])
            self.assertEqual(len(list(store.iter_matches())), 1)
            self.assertEqual(len(list(store.iter_history())), 1)

    def test_revealed_value_must_hold_three_seconds_after_last_change(self):
        with TemporaryDirectory() as path, patch("auction_advisor.vision.merge.time.monotonic") as clock:
            complete = self.reader.read(self.image, 600000)
            saved = []
            session = MatchSession(MatchStore(Path(path)), saved.append,
                                   lambda image, value: dict(complete, box_value=value))
            session.active = True
            session.match_id = "match_20261207_210351"

            def frame(at, value):
                clock.return_value = at
                session.update(self.image, {"stage": "settle", "settle": {"box_value": value}}, {})

            frame(10.0, 600000)
            frame(10.3, 600000)
            self.assertFalse(saved, "two matching frames can still be part of the reveal")
            frame(11.0, 700000)
            frame(12.0, 700000)
            frame(13.0, 700000)
            frame(13.9, 700000)
            self.assertFalse(saved)
            frame(14.0, 700000)
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]["settle"]["box_value"], 700000)

    def test_lost_observation_restarts_the_clock_even_after_the_match_was_saved(self):
        session = MatchSession(None, None, None)
        session.active = session.settle_saved = True

        def frame(at, value=600000):
            session.update(self.image, {"stage": "settle", "settle": {"box_value": value}}, {}, captured_at=at)

        frame(10.0)
        frame(13.0)  # An unobserved interval does not count as stable.
        self.assertFalse(session.settle_reveal_stable)
        frame(14.0)
        frame(15.0, None)
        frame(16.0)
        frame(17.0)
        frame(18.0)
        self.assertFalse(session.settle_reveal_stable)
        frame(19.0)
        self.assertTrue(session.settle_reveal_stable)
        frame(19.3, 700000)
        self.assertFalse(session.settle_reveal_stable)

    def test_pending_settlement_saves_to_original_match_after_leaving_the_screen(self):
        with TemporaryDirectory() as path:
            store = MatchStore(Path(path))
            saved = []
            submissions = []
            session = MatchSession(store, saved.append, self.reader.read)
            session.active = True
            old_match = session.match_id = "match_20261207_210351"

            def submit(read, *args):
                future = Future()
                submissions.append((future, read, args))
                return future

            session.submit_settlement = submit
            frame = {"stage": "settle", "settle": {"box_value": 600000, "winner_cost": 700000}}
            for captured_at in (10.0, 11.0, 12.0, 13.0, 13.3):
                session.update(self.image, frame, {}, captured_at=captured_at)
            self.assertEqual(len(submissions), 1)
            self.assertFalse(saved)

            session.update_flow_flags({"stage": "lobby"})
            session.collect_text_clues({"stage": "buy", "round_num": 1})
            self.assertNotEqual(session.match_id, old_match)
            future, read, args = submissions[0]
            self.assertIsNot(args[0], self.image)
            future.set_result(read(*args))
            session.poll_settlement()
            session.poll_settlement()
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]["match_id"], old_match)
            self.assertEqual(saved[0]["settled_board"]["status"], "complete")
            self.assertFalse(session.settle_saved)

    def test_disambiguates_lookalike_item_using_box_value(self):
        from auction_advisor.settlement_board import _Item, _board_record, _disambiguate_by_box_value

        card_wrong = {"idx": 97, "rarity": "S", "type": "音像文件", "value": 340000}
        card_right = {"idx": 84, "rarity": "S", "type": "音像文件", "value": 460000}
        card_fixed = {"idx": 1, "rarity": "A", "type": "工业物资", "value": 100000}
        items = [
            _Item(frozenset({(0, 0)}), 0, 0, 1, 1, catalog=card_fixed, score=0.98, margin=0.35, candidates=((card_fixed, 0.98),)),
            _Item(
                frozenset({(0, 11)}), 0, 11, 1, 1,
                catalog=card_wrong, score=0.9257, margin=0.003,
                candidates=((card_wrong, 0.9257), (card_right, 0.9227)),
            ),
        ]
        # top-1 sum is 440,000, real box_value is 560,000 -> picks card_right
        fixed = _disambiguate_by_box_value(items, 560000)
        self.assertIsNotNone(fixed)
        board = _board_record(fixed, 560000)
        self.assertEqual(board["status"], "complete")
        self.assertEqual(board["items"][1]["exact_idx"], 84)
        self.assertEqual(board["items"][1]["exact_value"], 460000)

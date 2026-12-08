import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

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
            session.update(self.image, frame, {})
            self.assertFalse(updates)
            session.update(self.image, frame, {})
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

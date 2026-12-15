from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from auction_advisor.storage import MatchStore
from auction_advisor.web_data import load_detail


class HistoryDetailTests(unittest.TestCase):
    def test_detail_reads_only_requested_match(self):
        with TemporaryDirectory() as root:
            store = MatchStore(Path(root))
            mid = "match_20261213_175019"
            store.save_match({"match_id": mid, "text_clues": ["线索"]})
            with patch.object(store, "iter_matches", side_effect=AssertionError("扫描了历史记录")):
                self.assertEqual(load_detail(store, mid)["text_clues"], ["线索"])

    def test_mismatched_filename_finds_correct_record(self):
        with TemporaryDirectory() as root:
            store = MatchStore(Path(root))
            mid = "match_20261213_175019"
            path = store.save_match({"match_id": mid, "text_clues": ["旧记录"]})
            path.rename(path.with_name("legacy_log.json"))
            path.write_text('{"match_id":"other"}', encoding="utf-8")
            self.assertEqual(load_detail(store, mid)["text_clues"], ["旧记录"])
            self.assertIsNone(load_detail(store, "missing"))

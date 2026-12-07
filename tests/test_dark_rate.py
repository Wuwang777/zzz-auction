import unittest

from auction_advisor.dark_rate import DarkRate


class DarkRateTests(unittest.TestCase):
    def test_training_uses_r3_prefix_and_complete_boards_only(self):
        items = [
            {"rarity": "A", "r": 0, "c": 2, "w": 1, "h": 1, "cells": 1, "exact_value": 1000},
            {"rarity": "S", "r": 0, "c": 0, "w": 2, "h": 1, "cells": 2, "exact_value": 5000},
        ]
        records = [{"settled_board": {"status": status, "items": items}}
                   for status in ("complete", "partial")]
        self.assertEqual(DarkRate.fit(records).examples, ((2, 2, 2500),))

    def test_local_model_discounts_distant_areas_and_shrinks_to_baseline(self):
        examples = ((12, 12, 100), (60, 60, 300))
        local = DarkRate(examples, bandwidth=12)
        pooled = DarkRate(examples, bandwidth=None)
        self.assertLess(local(12, 200), pooled(12, 200))
        self.assertGreater(local(60, 200), pooled(60, 200))
        self.assertEqual(DarkRate.fit([])(10, 200), 200)
        self.assertEqual(DarkRate(examples, bandwidth=12, robust=True)(12, 200), 200)

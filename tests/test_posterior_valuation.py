from importlib.util import find_spec
from math import exp
from random import Random
import unittest

if find_spec("ortools") is None:
    raise unittest.SkipTest("Install ortools from requirements.txt to test CP-SAT")

from auction_advisor.catalog import CatalogItem
from auction_advisor.posterior_valuation import BoardPacking, summarize_samples, visible_slots
from auction_advisor.shape_sampling import ShapeSampler


class PosteriorTests(unittest.TestCase):
    def test_shape_proposal_conditions_counts_and_area_and_keeps_probability_mass(self):
        small = CatalogItem(1, "A", "example", 1000, 1, 1)
        large = CatalogItem(2, "A", "example", 2000, 2, 1)
        sampler = ShapeSampler(("A",), {"A": [small, large]}, {1: 0.75, 2: 0.25}, BoardPacking([]))
        options = (((1, 2), (1, 1)),)
        shapes, weight = sampler.draw(Random(1), options, 3, 3)
        self.assertEqual(sorted(shapes), [("A", (1, 1)), ("A", (2, 1))])
        self.assertAlmostEqual(exp(weight), 0.5 * 2 * 0.75 * 0.25)
        self.assertIsNone(sampler.draw(Random(1), options, 3, 3, total_count=1))

    def test_impossible_shapes_lose_mass_before_sampling(self):
        fixed = [{"r": 0, "c": 0, "w": 11, "h": 10, "dashed": False}]
        items = [CatalogItem(1, "A", "example", 1000, 1, 1),
                 CatalogItem(2, "A", "example", 2000, 2, 1)]
        sampler = ShapeSampler(("A",), {"A": items}, {1: 0.75, 2: 0.25}, BoardPacking(fixed))
        shapes, weight = sampler.draw(Random(1), (((1,), (1,)),), 1, 10)
        self.assertEqual(shapes, [("A", (1, 1))])
        self.assertAlmostEqual(exp(weight), 0.75)

    def test_total_count_and_area_are_conditioned_jointly_across_rarities(self):
        small = CatalogItem(1, "A", "example", 1000, 1, 1)
        large = CatalogItem(2, "S", "example", 2000, 2, 1)
        sampler = ShapeSampler(("A", "S"), {"A": [small], "S": [large]},
                               {1: 1.0, 2: 1.0}, BoardPacking([]))
        options = (((0, 1), (1, 1)), ((0, 1), (1, 3)))
        shapes, weight = sampler.draw(Random(1), options, 2, 3, total_count=1)
        self.assertEqual(shapes, [("S", (2, 1))])
        self.assertAlmostEqual(exp(weight), 0.5 * 0.75)

    def test_full_prefix_uses_anchors_and_rejects_internal_holes_beyond_the_last_anchor(self):
        fixed = [{"r": 0, "c": 1, "w": 1, "h": 1, "dashed": True}]
        packing = BoardPacking(fixed, packed_prefix=True)
        anchor = [(1, (1, 1))]
        self.assertEqual(packing.required, {0})
        self.assertTrue(BoardPacking(fixed, require_interior=True).feasible(anchor, [(1, 2), (1, 1)]))
        self.assertFalse(packing.feasible(anchor, [(1, 2), (1, 1)]))
        self.assertTrue(packing.feasible(anchor, [(1, 1), (2, 1)]))

    def test_required_gap_uses_solid_outlines_and_can_be_filled_by_singletons(self):
        fixed = [{"r": 0, "c": 2, "w": 1, "h": 1, "dashed": False},
                 {"r": 1, "c": 3, "w": 1, "h": 1, "dashed": True}]
        strict = BoardPacking(fixed, require_interior=True)
        self.assertEqual(strict.required, {0, 1})
        anchor = [(15, (1, 1))]
        self.assertTrue(BoardPacking(fixed).feasible(anchor, [(1, 2)]))
        self.assertFalse(strict.feasible(anchor, [(1, 2)]))
        self.assertTrue(strict.feasible(anchor, [(1, 2), (1, 1)]))
        self.assertTrue(strict.feasible(anchor, [(1, 1), (1, 1)]))
        self.assertFalse(strict.feasible(anchor, [(1, 1)]))

    def test_area_alone_cannot_fit_a_hidden_rectangle(self):
        # The two remaining cells are diagonally separated.
        fixed = [{"r": r, "c": c, "w": 1, "h": 1, "dashed": False}
                 for r in range(10) for c in range(12) if (r, c) not in {(8, 10), (9, 11)}]
        packing = BoardPacking(fixed)
        self.assertTrue(packing.feasible([], [(1, 1), (1, 1)]))
        self.assertFalse(packing.feasible([], [(2, 1)]))

    def test_dashed_shapes_cannot_share_the_same_free_cell(self):
        fixed = [{"r": r, "c": c, "w": 1, "h": 1, "dashed": c in (0, 2) and r == 0}
                 for r in range(10) for c in range(12) if (r, c) != (0, 1)]
        packing = BoardPacking(fixed)
        self.assertTrue(packing.feasible([(0, (2, 1)), (2, (1, 1))], []))
        self.assertFalse(packing.feasible([(0, (2, 1)), (2, (2, 1))], []))

    def test_incompatible_visible_catalog_evidence_is_reported(self):
        catalog = (CatalogItem(7, "Z", "example", 5000, 1, 1),)
        observed = {"w": 1, "h": 1, "dashed": False, "rarity": "Z", "exact_idx": 8}
        self.assertIsNone(visible_slots([observed], catalog, {7: 1.0}, 4))

    def test_weighted_quantiles_and_weak_support(self):
        from math import log

        result = summarize_samples([(100, 0), (500, log(9))], 2)
        self.assertEqual((result.mean, result.p15, result.p85), (460, 500, 500))
        self.assertEqual(result.unknown, 2)
        self.assertEqual(result.status, "low_effective_samples")

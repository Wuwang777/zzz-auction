"""视觉精确缓存：命中必须与重算结果完全一致。"""

from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageDraw

from auction_advisor.resources import load_resources
from auction_advisor.vision.cache import CachedOcr, VisionCache
from auction_advisor.vision.parse import VisionAnalyzer


def _frame(seed: int = 0, bright_band: bool = True) -> Image.Image:
    """构造一张能走完棋盘识别路径的合成帧。"""
    rng = np.random.default_rng(seed)
    arr = (rng.integers(40, 120, size=(720, 1280, 3))).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    # 棋盘区域画成亮色网格，让轮廓/品质判定有东西可读
    for row in range(10):
        for col in range(12):
            x = 178 + col * 45
            y = 157 + row * 45
            color = (240, 240, 240) if (row + col) % 3 else (200, 170, 90)
            draw.rectangle([x + 2, y + 2, x + 42, y + 42], outline=color, width=2)
    if bright_band:
        draw.rectangle([280, 633, 500, 641], fill=(200, 200, 200))
    return img


class BoardCacheTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent.parent
        self.vision = VisionAnalyzer(load_resources(root / "assets").templates)

    def test_same_pixels_return_equal_but_independent_copy(self):
        img = _frame()
        first = self.vision.parse_board(img)
        self.assertIsNotNone(first)
        second = self.vision.parse_board(img)
        self.assertEqual(first, second)
        self.assertIsNot(first, second, "命中必须返回副本，避免下游改动污染缓存")
        self.assertEqual(self.vision.cache.stats["board_hit"], 1)
        third = self.vision.parse_board(img)
        self.assertEqual(self.vision.cache.stats["board_hit"], 2)
        self.assertEqual(first, third)

    def test_pixel_change_invalidates(self):
        img = _frame()
        first = self.vision.parse_board(img)
        changed = img.copy()
        changed.putpixel((300, 300), (0, 255, 0))
        second = self.vision.parse_board(changed)
        self.assertEqual(self.vision.cache.stats["board_hit"], 0)
        self.assertEqual(self.vision.cache.stats["board_miss"], 2)
        # 单格变色不改变轮廓结构，但必须走重算路径
        self.assertEqual(len(first["items"]), len(second["items"]))

    def test_mutation_after_hit_does_not_leak(self):
        img = _frame()
        first = self.vision.parse_board(img)
        first["items"].append({"r": 99, "c": 99})
        second = self.vision.parse_board(img)
        self.assertNotIn({"r": 99, "c": 99}, second["items"])


class OcrCacheTests(unittest.TestCase):
    def test_identical_input_hits_once(self):
        calls = []

        def fake_ocr(arr, use_det=True):
            calls.append(use_det)
            return ([(0, 0, 1, 1, "文本", 0.9)], 1.0)

        cache = VisionCache()
        cached = cache.wrap_ocr(fake_ocr)
        arr = np.zeros((26, 180, 3), dtype=np.uint8)
        a = cached(arr)
        b = cached(arr)
        self.assertEqual(len(calls), 1)
        self.assertEqual(a, b)
        self.assertEqual(cache.stats["ocr_hit"], 1)

        # 不同参数或不同像素都必须重算
        cached(arr, use_det=False)
        cached(np.full((26, 180, 3), 3, dtype=np.uint8))
        self.assertEqual(len(calls), 3)
        self.assertEqual(cache.stats["ocr_miss"], 3)

    def test_wrap_is_idempotent_and_transparent(self):
        class Impl:
            backend = "cpu"

            def __call__(self, arr):
                return ([], 0)

        cache = VisionCache()
        once = cache.wrap_ocr(Impl())
        twice = cache.wrap_ocr(once)
        self.assertIs(once, twice)
        self.assertEqual(once.backend, "cpu")

    def test_lru_evicts_beyond_capacity(self):
        cache = VisionCache(ocr_capacity=2)
        for index in range(4):
            cache.ocr_put(("k", index), index)
        self.assertEqual(cache.snapshot()["ocr_entries"], 2)


class ParseScreenCacheTests(unittest.TestCase):
    def test_second_pass_reuses_every_ocr_region(self):
        root = Path(__file__).resolve().parent.parent
        vision = VisionAnalyzer(load_resources(root / "assets").templates)
        calls = []

        def fake_ocr(arr, *args, **kwargs):
            calls.append(arr.shape)
            return ([], 0.0)

        img = _frame()
        vision.parse_screen(img, fake_ocr)
        first = len(calls)
        self.assertGreater(first, 0)
        vision.parse_screen(img, fake_ocr)
        self.assertEqual(len(calls), first, "同一帧第二次解析不应再调 OCR")
        snap = vision.cache.snapshot()
        self.assertEqual(snap["ocr_miss"], first)
        self.assertEqual(snap["ocr_hit"], first)


class VisionTimingTests(unittest.TestCase):
    def test_snapshot_reports_rates(self):
        cache = VisionCache()
        cache.board_get(("a",))
        cache.board_put(("a",), {"items": []})
        cache.board_get(("a",))
        snap = cache.snapshot()
        self.assertEqual(snap["board_hit"], 1)
        self.assertEqual(snap["board_miss"], 1)
        self.assertEqual(snap["board_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()

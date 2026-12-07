import unittest

from auction_advisor.action_hints import ActionHint, screen_hint_rect
from auction_advisor.executor.overlay import _render_hint


class OverlayBitmapTests(unittest.TestCase):
    def test_hint_bitmap_keeps_the_button_center_transparent(self):
        bounds = {"left": -1920, "top": 25, "width": 1920, "height": 1080}
        hint = ActionHint("test", (0.78, 0.85, 0.93, 0.94), "点击继续")
        for scale in (1.0, 1.5):
            with self.subTest(scale=scale):
                (left, top), image = _render_hint(bounds, hint, scale)
                x1, y1, x2, y2 = map(round, screen_hint_rect(bounds, hint))
                alpha = image.getchannel("A")
                self.assertLess(image.width, bounds["width"] / 4)
                self.assertLess(image.height, bounds["height"] / 4)
                self.assertEqual(alpha.getpixel(((x1 + x2) // 2 - left, (y1 + y2) // 2 - top)), 0)
                self.assertEqual(alpha.getpixel(((x1 + x2) // 2 - left, y1 - top)), 255)

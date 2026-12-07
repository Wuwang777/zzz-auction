from dataclasses import replace
from time import monotonic
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from auction_advisor import confirmation
from auction_advisor.action_hints import ActionHint
from auction_advisor.resources import VisionTemplates
from auction_advisor.scanner import ScanWorker
from auction_advisor.executor.click import Takeover, _target_point
from auction_advisor.vision import VisionAnalyzer


CASES = (
    ("bid_limit_confirm", "确定", 628, ((350, "盲盒竞拍出价次数已达上限，无法继续出价"),)),
    ("bid_low_confirm", "确定", 628, ((350, "出价过低，请按最新价格重新出价"),)),
    ("coin_reward_confirm", "确认", 730, ((281, "获得"), (418, "竞拍硬币"))),
)
BOUNDS = {"hwnd": 1, "left": 0, "top": 0, "width": 1280, "height": 720}


def sample(case, label=None):
    _, expected_label, center, lines = case
    center_y = round(center * 2 / 3)
    image = Image.new("RGB", (1280, 720), "#121212")
    draw = ImageDraw.Draw(image)
    draw.ellipse((556, center_y - 11, 580, center_y + 11), fill="#00c000")
    for y, text in (*lines, (center_y, expected_label)):
        draw.rectangle((630, y - 5, 630 + min(180, len(text) * 8), y + 5), fill="white")
    crop_top = 330 if center == 628 else 262

    def ocr(_):
        return [([(0, y - crop_top)] * 4, text, .99)
                for y, text in (*lines, (center_y, label or expected_label))], None

    return image, ocr


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.vision = VisionAnalyzer(VisionTemplates({}, {}))
        self.worker = ScanWorker(None, None, self.vision, None, None)

    def scan(self, image, ocr):
        state = self.vision.parse_screen(image, ocr)
        now = monotonic()
        return self.worker._process_state(
            image, state, state["stage"], BOUNDS, now, "test", self.worker.options, now, True,
        )

    def test_suggests_and_clicks_each_confirm_only_once(self):
        takeover = Takeover()
        takeover.enable(True)
        takeover.armed_at = 0
        with patch("auction_advisor.executor.click.is_game_foreground", return_value=True), patch(
            "auction_advisor.executor.click._click", return_value=True,
        ) as click, patch("auction_advisor.executor.click._capture_current") as capture:
            for index, case in enumerate(CASES, 1):
                image, ocr = sample(case)
                update = self.scan(image, ocr)
                hint, = update.action_hints
                key, label, center, _ = case
                self.assertEqual((hint.key, hint.label), (key, label))
                self.assertIn(label, update.head)
                point = _target_point(BOUNDS, hint)
                self.assertEqual(point.x, 640)
                self.assertAlmostEqual(point.y, center * 2 / 3, delta=1)
                takeover.last_click = 0
                capture.return_value = Image.new("RGB", image.size)
                takeover.process(update)
                self.assertEqual(click.call_count, index - 1)
                capture.return_value = image
                takeover.process(update)
                takeover.last_click = 0
                takeover.process(update)
                self.assertEqual(click.call_count, index)

    def test_unknown_dialog_does_not_recommend_a_button(self):
        image, ocr = sample(CASES[0], label="取消")
        update = self.scan(image, ocr)
        self.assertEqual(update.stage, confirmation.STAGE)
        self.assertEqual(update.action_hints, ())

    def test_limit_dialog_does_not_reset_bid_click_history(self):
        takeover = Takeover()
        takeover.enable(True)
        takeover.armed_at = 0
        image, ocr = sample(CASES[0])
        dialog = self.scan(image, ocr)
        bid = replace(
            dialog, stage="final_bid", timer=10, action_bid=100,
            action_hints=(ActionHint("final_min_bid", (.6, .9, .7, .95), "最低出价"),),
        )
        with patch("auction_advisor.executor.click.is_game_foreground", return_value=True), patch(
            "auction_advisor.executor.click._click", return_value=True,
        ) as click, patch("auction_advisor.executor.click._capture_current", return_value=image):
            takeover.process(bid)
            takeover.last_click = 0
            takeover.process(dialog)
            takeover.last_click = 0
            takeover.process(bid)
            self.assertEqual([call.args[1].key for call in click.call_args_list], [
                "final_min_bid", "bid_limit_confirm",
            ])

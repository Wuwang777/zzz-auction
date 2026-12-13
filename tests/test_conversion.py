from dataclasses import replace
from time import monotonic
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from auction_advisor.conversion import STAGE, _point, action_matches, advise, read_dialog
from auction_advisor.scanner import ScanUpdate
from auction_advisor.executor.click import Takeover


def sample_image(z_checked=False, s_checked=False):
    image = Image.new("RGB", (1280, 720), "#111111")
    draw = ImageDraw.Draw(image)
    draw.rectangle((620, 175, 660, 192), fill="#b3a46d")
    draw.rectangle((657, 545, 681, 564), fill="#02bd06")
    for col, color, checked in ((0, "#cc393d", z_checked), (1, "#d4ad43", s_checked)):
        x, y = 510 + col * 131.2, 448
        draw.rectangle((*_point(x + 5, y), *_point(x + 103, y + 90)), fill=color)
        cx, cy = _point(x + 97, y + 8)
        draw.ellipse((cx - 15, cy - 15, cx + 15, cy + 15), fill="#202020")
        draw.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill="#d7d000")
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill="#050505")
        if checked:
            draw.line(((cx - 5, cy), (cx - 1, cy + 4), (cx + 6, cy - 4)), fill="white", width=3)
    return image


def sample_dialog(z_checked=False, s_checked=False):
    ocr = lambda _: ([([], "选择物品，放入研究站仓库", .99)], None)
    return read_dialog(np.array(sample_image(z_checked, s_checked)), ocr)


class ConversionTests(unittest.TestCase):
    def test_unknown_grade_is_skipped_even_with_retention_enabled(self):
        # Desaturate the S card without changing its checkbox.
        image = sample_image()
        rgb = np.array(image)
        rgb[(rgb == [212, 173, 67]).all(axis=2)] = 120
        image = Image.fromarray(rgb)
        dialog = read_dialog(rgb, lambda _: ([([], "选择物品放入仓库", .99)], None))
        self.assertIsNone(dialog["items"][1]["rarity"])
        self.assertTrue(action_matches(image, (False, False), "conversion_next"))
        self.assertTrue(action_matches(image, (True, True), "conversion_keep_0"))
        self.assertIs(dialog["items"][1]["selected"], False)
        self.assertTrue(action_matches(image, (False, True), "conversion_next"))
        self.assertFalse(action_matches(image, (True, True), "conversion_next"))
        dialog["items"][0]["selected"] = True
        _, detail, _, hints = advise(dialog, True, True)
        self.assertEqual(hints[0].key, "conversion_next")
        self.assertIn("将被转换", detail)
        dialog["items"][1]["selected"] = True
        self.assertEqual(advise(dialog, True, True)[3][0].key, "conversion_next")
        dialog["items"][1]["selected"] = None
        self.assertFalse(advise(dialog, True, True)[3])

    def test_unconfirmed_empty_or_only_ambiguous_dialog_never_advances(self):
        for dialog in (
            dict(sample_dialog(), confirmed=False),
            {"confirmed": True, "items": []},
            {"confirmed": True, "items": [{"index": 0, "rarity": None, "selected": None}]},
        ):
            self.assertFalse(advise(dialog, False, False)[3])

    def test_z_and_s_settings_are_independent_and_empty_slots_are_ignored(self):
        dialog = sample_dialog()
        self.assertEqual(
            [(item["rarity"], item["selected"]) for item in dialog["items"]],
            [("Z", False), ("S", False)],
        )
        for keep_z, keep_s, expected in (
            (True, False, "conversion_keep_0"), (False, True, "conversion_keep_1"),
            (True, True, "conversion_keep_0"), (False, False, "conversion_next"),
        ):
            self.assertEqual(advise(dialog, keep_z, keep_s)[3][0].key, expected)

    def test_waits_for_checked_state_before_recommending_next(self):
        self.assertEqual(advise(sample_dialog(z_checked=True), True, True)[3][0].key, "conversion_keep_1")
        checked = sample_dialog(z_checked=True, s_checked=True)
        self.assertEqual(advise(checked, True, True)[3][0].key, "conversion_next")
        checked["items"][0]["selected"] = None
        self.assertEqual(advise(checked, True, True)[3], ())

    def test_takeover_clicks_each_retention_slot_once_and_rechecks_before_next(self):
        takeover = Takeover()
        takeover.enable(True)
        with patch("auction_advisor.executor.click.is_game_foreground", return_value=True), patch(
            "auction_advisor.executor.click._click", return_value=True
        ) as click, patch(
            "auction_advisor.executor.click._capture_current", return_value=sample_image()
        ) as capture:
            first = ScanUpdate(
                "", "", "", game_rect={"hwnd": 1}, stage=STAGE,
                captured_in_foreground=True, captured_at=monotonic() + .001,
                action_hints=advise(sample_dialog(), True, True)[3], retention=(True, True),
            )
            takeover.process(first)
            takeover.last_click = 0
            takeover.process(first)
            self.assertEqual(click.call_count, 1)
            capture.return_value = sample_image(z_checked=True)
            second = replace(first, action_hints=advise(sample_dialog(z_checked=True), True, True)[3])
            takeover.process(second)
            self.assertEqual(click.call_count, 2)
            finish = replace(first, action_hints=advise(sample_dialog(True, True), True, True)[3])
            takeover.last_click = 0
            takeover.process(finish)
            self.assertEqual(click.call_count, 2)
            capture.return_value = sample_image(True, True)
            takeover.process(finish)
            self.assertEqual(click.call_count, 3)
            self.assertEqual(click.call_args.args[1].key, "conversion_next")
            takeover.last_click = 0
            takeover.process(finish)
            self.assertEqual(click.call_count, 3)

    def test_takeover_clicks_next_directly_when_no_retention_enabled(self):
        takeover = Takeover()
        takeover.enable(True)
        with patch("auction_advisor.executor.click.is_game_foreground", return_value=True), patch(
            "auction_advisor.executor.click._click", return_value=True
        ) as click, patch(
            "auction_advisor.executor.click._capture_current", return_value=sample_image()
        ):
            update = ScanUpdate(
                "", "", "", game_rect={"hwnd": 1}, stage=STAGE,
                captured_in_foreground=True, captured_at=monotonic() + .001,
                action_hints=advise(sample_dialog(), False, False)[3], retention=(False, False),
            )
            takeover.process(replace(update, retention=None))
            click.assert_not_called()
            takeover.process(update)
            self.assertEqual(click.call_count, 1)
            self.assertEqual(click.call_args.args[1].key, "conversion_next")

from dataclasses import replace
from contextlib import nullcontext
from types import SimpleNamespace
from time import monotonic
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from auction_advisor.action_hints import resolve_action_hints
from auction_advisor.scanner import ScanUpdate
from auction_advisor.executor.click import Takeover, _same_screen, _same_settlement_value, _target_point, capture_action_patches


class TakeoverTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("auction_advisor.executor.click.is_game_foreground", return_value=True))

    def test_buy_click_requires_new_purchase_confirmation_before_continue(self):
        takeover = Takeover()
        buy = ScanUpdate(
            "", "", "", stage="buy", round_num=1, game_rect={"hwnd": 1},
            action_hints=resolve_action_hints("buy", {}, {"headline": "建议买第 1 条"}),
            captured_at=10.1, captured_in_foreground=True,
        )
        skip = replace(
            buy, captured_at=11.0, buy_continue_reason="skip",
            action_hints=resolve_action_hints("buy", {}, {"headline": "不买，点继续"}),
        )
        with patch("auction_advisor.executor.click.monotonic", return_value=10.0) as clock, patch(
            "auction_advisor.executor.click._click", return_value=True
        ) as click, patch("auction_advisor.executor.click._same_screen", return_value=True) as check:
            takeover.enable(True)
            clock.return_value = 10.2
            takeover.process(buy)
            clock.return_value = 11.2
            takeover.process(skip)
            confirmed = replace(skip, buy_continue_reason="purchased")
            takeover.process(replace(confirmed, captured_at=10.15))
            check.assert_not_called()
            click.assert_called_once()
            check.return_value = False
            takeover.process(confirmed)
            click.assert_called_once()
            check.return_value = True
            takeover.process(confirmed)
            self.assertEqual(click.call_args.args[1].key, "continue_btn")
            self.assertEqual(click.call_count, 2)
            clock.return_value = 12.2
            takeover.process(replace(skip, round_num=2, captured_at=12.0))
            self.assertEqual(click.call_count, 3)

    def test_requires_fresh_foreground_recommendation_and_clicks_once(self):
        takeover = Takeover()
        advice = {"headline": "🛒 建议买第 1 条 (3,000)"}
        frame = ScanUpdate(
            advice["headline"], "", "", stage="buy", round_num=1,
            game_rect={"hwnd": 1}, action_hints=resolve_action_hints("buy", {}, advice),
            captured_at=monotonic() - 0.1, captured_in_foreground=True,
        )
        with patch("auction_advisor.executor.click._f4_pressed", return_value=False), patch(
            "auction_advisor.executor.click._click", return_value=True,
        ) as click, patch("auction_advisor.executor.click.monotonic", return_value=monotonic()) as clock:
            takeover.process(frame)
            takeover.enable(True)
            takeover.process(frame)
            takeover.process(replace(frame, captured_at=monotonic(), captured_in_foreground=False))
            click.assert_not_called()
            fresh = replace(frame, captured_at=clock.return_value + 0.1)
            clock.return_value += 0.2
            takeover.process(fresh)
            takeover.last_click = 0
            takeover.process(fresh)
            click.assert_called_once_with(frame.game_rect, frame.action_hints[0])
            takeover.enable(False)
            takeover.process(replace(fresh, round_num=2))
            self.assertEqual(click.call_count, 1)

    def test_final_bid_rejects_expired_frame_and_new_price_rearms(self):
        takeover = Takeover()
        advice = {"headline": "⚡ 最后3s！可跟到 50万"}
        hints = resolve_action_hints("final_bid", {"timer": 3}, advice)
        with patch("auction_advisor.executor.click._f4_pressed", return_value=False), patch(
            "auction_advisor.executor.click._click", return_value=True,
        ) as click, patch("auction_advisor.executor.click.monotonic", return_value=10.0) as clock:
            takeover.enable(True)
            frame = ScanUpdate(
                advice["headline"], "", "", stage="final_bid", timer=0,
                game_rect={"hwnd": 1}, action_hints=hints,
                captured_at=10.1, captured_in_foreground=True,
            )
            clock.return_value = 10.2
            takeover.process(frame)
            click.assert_not_called()
            takeover.process(replace(frame, timer=3))
            takeover.last_click = 0
            takeover.process(replace(frame, timer=2, action_bid=500000))
            self.assertEqual(click.call_count, 2)

    def test_final_bid_window_uses_remaining_time_after_ocr(self):
        takeover = Takeover(final_bid_seconds=3)
        advice = {"headline": "⚡ 最后4s！可跟到 50万"}
        frame = ScanUpdate(
            advice["headline"], "", "", stage="final_bid", timer=4,
            game_rect={"hwnd": 1}, action_hints=resolve_action_hints("final_bid", {"timer": 4}, advice),
            captured_at=11.0, captured_in_foreground=True,
        )
        with patch("auction_advisor.executor.click._click", return_value=True) as click, patch(
            "auction_advisor.executor.click.monotonic", return_value=10.0,
        ) as clock:
            takeover.enable(True)
            clock.return_value = 11.5
            self.assertIn("等待剩余 3 秒", takeover.process(frame))
            click.assert_not_called()
            clock.return_value = 12.1
            takeover.process(frame)
            click.assert_called_once_with(frame.game_rect, frame.action_hints[0], deadline=15.0)
            self.assertEqual(takeover.set_final_bid_seconds(1), 1)
            self.assertEqual(takeover.set_final_bid_seconds(0), 1)

    def test_slow_ocr_can_act_after_the_target_is_revalidated(self):
        takeover = Takeover()
        advice = {"headline": "🛒 建议买第 1 条 (3,000)"}
        rect = {"hwnd": 1, "left": 0, "top": 0, "width": 1280, "height": 720}
        hints = resolve_action_hints("buy", {}, advice)
        with patch("auction_advisor.executor.click._f4_pressed", return_value=False), patch(
            "auction_advisor.executor.click._click", return_value=True,
        ) as click, patch("auction_advisor.executor.click.monotonic", return_value=10.0) as clock, patch(
            "auction_advisor.executor.click._same_screen", return_value=True,
        ) as same_screen:
            takeover.enable(True)
            update = ScanUpdate(
                advice["headline"], "", "", stage="buy", game_rect=rect, action_hints=hints,
                captured_at=10.1, captured_in_foreground=True,
                action_patches=(b"frame",),
            )
            clock.return_value = 12.05
            takeover.process(update)
            same_screen.assert_called_once_with(rect, hints[0], update.action_patches)
            click.assert_called_once()
            takeover.last_click = 0
            same_screen.return_value = False
            changed = replace(update, round_num=2)
            self.assertIn("变化", takeover.process(changed))
            click.assert_called_once()

    def test_recheck_ignores_countdown_but_rejects_changed_button(self):
        advice = {"headline": "🛒 建议买第 1 条 (3,000)"}
        hint = resolve_action_hints("buy", {}, advice)[0]
        bounds = {"left": 0, "top": 0, "width": 1280, "height": 720}
        original = Image.new("RGB", (1280, 720), "#355b7d")
        expected = capture_action_patches(original, bounds, hint)
        current = original.copy()
        capture = SimpleNamespace(grab=lambda rect: (current, None))
        with patch("auction_advisor.executor.click.client_rect", return_value=bounds), patch(
            "auction_advisor.executor.click.WindowsCapture", return_value=nullcontext(capture),
        ):
            ImageDraw.Draw(current).rectangle((575, 20, 700, 70), fill="white")
            self.assertTrue(_same_screen({"hwnd": 1, **bounds}, hint, expected))
            ImageDraw.Draw(current).rectangle((1061, 260, 1183, 289), fill="white")
            self.assertFalse(_same_screen({"hwnd": 1, **bounds}, hint, expected))

    def test_settlement_requires_stability_and_rechecks_even_a_fresh_suggestion(self):
        takeover = Takeover()
        hints = resolve_action_hints("settle", {}, {"headline": "下一步"},
                                     {"settle_can_continue": True})
        frame = ScanUpdate("下一步", "", "", stage="settle", game_rect={"hwnd": 1},
                           action_hints=hints, captured_in_foreground=True, captured_at=10.1,
                           action_patches=(b"value",))
        with patch("auction_advisor.executor.click.monotonic", return_value=10.0) as clock, patch(
            "auction_advisor.executor.click._same_screen", return_value=False,
        ) as recheck, patch("auction_advisor.executor.click._click", return_value=True) as click:
            takeover.enable(True)
            clock.return_value = 10.2
            takeover.process(frame)
            recheck.assert_not_called()
            ready = replace(frame, settle_can_continue=True)
            takeover.process(ready)
            recheck.assert_called_once()
            click.assert_not_called()
            recheck.return_value = True
            takeover.process(ready)
            click.assert_called_once()
            self.assertTrue(callable(click.call_args.kwargs["verify"]))

    def test_settlement_recheck_rejects_a_change_in_the_value_pixels(self):
        rect = {"hwnd": 1, "left": 0, "top": 0, "width": 1280, "height": 720}
        hint, = resolve_action_hints("settle", {}, {"headline": "下一步"},
                                     {"settle_can_continue": True})
        original = Image.new("RGB", (1280, 720))
        expected = capture_action_patches(original, rect, hint)
        current = original.copy()
        with patch("auction_advisor.executor.click._capture_current", return_value=current):
            self.assertTrue(_same_screen(rect, hint, expected))
            self.assertTrue(_same_settlement_value(rect, expected[-1]))
            current.putpixel((350, 337), (255, 255, 255))
            self.assertFalse(_same_screen(rect, hint, expected))
            self.assertFalse(_same_settlement_value(rect, expected[-1]))

    def test_overlay_center_matches_widescreen_letterbox(self):
        advice = {"headline": "🛒 建议买第 1 条 (3,000)"}
        hint = resolve_action_hints("buy", {}, advice)[0]
        bounds = {"width": 2560, "height": 1080, "left": -2560, "top": 57}
        point = _target_point(bounds, hint)
        self.assertEqual((point.x, point.y), (-556, 470))

    def test_bezier_path_reaches_target_with_natural_curve(self):
        import random
        from auction_advisor.executor.click import _bezier_path

        path = _bezier_path((100, 100), (700, 500), rng=random.Random(42))
        self.assertGreaterEqual(len(path), 10)
        self.assertEqual(path[-1], (700, 500))
        # 验证中间点存在非共线弧度偏移
        dx, dy = 600.0, 400.0
        max_dev = max(abs((px - 100) * dy - (py - 100) * dx) / (dx * dx + dy * dy) ** 0.5 for px, py in path)
        self.assertGreater(max_dev, 5.0)

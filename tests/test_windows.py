"""Windows 窗口抓屏（PrintWindow 穿透遮挡与 mss 回退）及管理员权限自检测试。"""

import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from auction_advisor import app
from auction_advisor.windows import WindowsCapture


class WindowsCaptureTests(unittest.TestCase):
    def test_grab_prefers_print_window_when_available(self):
        cap = WindowsCapture()
        cap.capture = MagicMock()
        fake_img = Image.new("RGB", (32, 32), (10, 20, 30))
        fake_sample = np.ones((2, 2, 3), dtype=np.int16)
        with patch.object(cap, "_grab_print_window", return_value=(fake_img, fake_sample)) as pw:
            img, sample = cap.grab({"hwnd": 12345, "left": 0, "top": 0, "width": 32, "height": 32})
        pw.assert_called_once_with(12345, 32, 32)
        cap.capture.grab.assert_not_called()
        self.assertIs(img, fake_img)
        self.assertIs(sample, fake_sample)

    def test_grab_falls_back_to_mss_when_print_window_returns_none(self):
        cap = WindowsCapture()
        raw_bgra = bytes([30, 20, 10, 255] * (32 * 32))
        cap.capture = MagicMock()
        cap.capture.grab.return_value = SimpleNamespace(size=(32, 32), bgra=raw_bgra)
        with patch.object(cap, "_grab_print_window", return_value=None) as pw:
            img, sample = cap.grab({"hwnd": 12345, "left": 10, "top": 20, "width": 32, "height": 32})
        pw.assert_called_once_with(12345, 32, 32)
        cap.capture.grab.assert_called_once_with({"left": 10, "top": 20, "width": 32, "height": 32})
        self.assertEqual(img.size, (32, 32))
        self.assertEqual(sample.shape, (2, 2, 3))


class AdminCheckTests(unittest.TestCase):
    def test_non_admin_shows_dialog_and_exits(self):
        with (
            patch.object(app, "is_admin", return_value=False),
            patch.object(ctypes.windll.user32, "MessageBoxW", return_value=1) as msgbox,
        ):
            rc = app.main([])
        self.assertEqual(rc, 1)
        msgbox.assert_called_once()
        args = msgbox.call_args.args
        self.assertIn("管理员身份", args[1])
        self.assertEqual(args[2], "需要管理员权限")


if __name__ == "__main__":
    unittest.main()

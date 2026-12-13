import unittest
from unittest.mock import Mock, patch

import numpy as np
from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

from auction_advisor.vision.ocr import TextDetector, TrtRtxInferSession, TrtTextDetector
from auction_advisor.events import ScanSettings, ScanUpdate
from auction_advisor.scanner import ScanWorker
from auction_advisor.vision.cache import VisionCache


class TensorRtProfileTests(unittest.TestCase):
    def test_normalization_does_not_upcast_wide_crop(self):
        detector = object.__new__(TrtTextDetector)
        detector.limit_type = "min"
        detector.limit_side_len = 736
        detector.mean = detector.std = None
        op = detector.get_preprocess(400)
        crop = np.full((100, 400, 3), 128, dtype=np.uint8)
        normalized = op.normalize(op.resize(crop))
        self.assertEqual(normalized.shape, (736, 2944, 3))
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized[0, 0], 128 / 127.5 - 1, atol=1e-6)

    def test_memory_error_resumes_on_cpu(self):
        self._check_cpu_recovery(None, [MemoryError("Unable to allocate 49.6 MiB"), {}])

    def test_private_commit_guard_skips_gpu_before_inference(self):
        self._check_cpu_recovery(6 * 1024**3, [{}])

    def _check_cpu_recovery(self, private_bytes, frames):
        gpu, cpu = object(), object()
        create = Mock(side_effect=[(gpu, "TRT-RTX0", True, None), (cpu, "CPU", False, None)])
        vision = Mock(templates=Mock(cards={}), cache=Mock(wraps=VisionCache()))
        worker = ScanWorker(None, create, vision, Mock(get_cell_ev=lambda tier: 100), None)
        worker.configure(ScanSettings(ocr_device="trt_rtx:0"))
        capture = Mock()
        capture.locate.return_value = {"width": 1920, "height": 1080}
        capture.grab.return_value = (None, np.zeros((2, 2)))
        vision.parse_screen.side_effect = frames
        worker._process_state = Mock(return_value=ScanUpdate("ok", "", ""))
        worker.stop_event.wait = Mock()
        worker.stop_event.is_set = lambda: capture.locate.call_count >= 3
        with (
            patch("auction_advisor.scanner.is_game_foreground", return_value=True),
            patch("auction_advisor.scanner.process_private_bytes", return_value=private_bytes),
            self.assertLogs("auction_advisor.scanner", level="ERROR"),
        ):
            worker._scan(capture)
        vision.cache.activate_ocr.assert_called_once_with(None)
        self.assertEqual(vision.parse_screen.call_count, len(frames))
        self.assertEqual([c.args[0] for c in create.call_args_list], ["trt_rtx:0", "cpu"])
        vision.parse_screen.assert_called_with(None, cpu)
        worker._process_state.assert_called_once()

    def test_detector_caps_only_input_that_would_exceed_the_profile(self):
        detector = object.__new__(TrtTextDetector)
        detector.limit_type = "min"
        detector.limit_side_len = 736
        detector.infer = Mock(max_shape=(1, 3, 2048, 4096))
        limits = []
        with patch.object(TextDetector, "__call__", lambda obj, _: limits.append(obj.limit_side_len)):
            detector(np.empty((239, 78, 3), dtype=np.uint8))
            detector(np.empty((259, 1040, 3), dtype=np.uint8))
        self.assertEqual(limits, [640, 736])
        self.assertEqual(detector.limit_side_len, 736)

    def test_failed_or_oversized_input_uses_cpu_without_replacing_gpu(self):
        session = object.__new__(TrtRtxInferSession)
        gpu = session.session = Mock()
        cpu = session._cpu_session = Mock()
        gpu.run.side_effect = [EPFail("single run failed"), "gpu"]
        cpu.run.return_value = "cpu"
        session.min_shape = (1, 3, 32, 32)
        session.max_shape = (1, 3, 64, 64)
        session.cpu_retries = 0
        session._input_name = "x"
        session._output_names = ["y"]

        valid = np.zeros((1, 3, 32, 32), dtype=np.float32)
        oversized = np.zeros((1, 3, 96, 32), dtype=np.float32)
        self.assertEqual(session(valid), "cpu")
        self.assertEqual(session(oversized), "cpu")
        self.assertEqual(session(valid), "gpu")
        self.assertIs(session.session, gpu)
        self.assertEqual(gpu.run.call_count, 2)
        self.assertEqual(session.cpu_retries, 2)

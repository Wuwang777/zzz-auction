import unittest
from unittest.mock import Mock, patch

import numpy as np
from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

from auction_advisor.vision.ocr import TextDetector, TrtRtxInferSession, TrtTextDetector


class TensorRtProfileTests(unittest.TestCase):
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

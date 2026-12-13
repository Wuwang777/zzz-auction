import unittest
from unittest.mock import Mock, patch

import numpy as np
from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

from auction_advisor.vision.ocr import (
    Float32TextDetector, TextDetector, TrtRtxInferSession, TrtTextDetector,
    _DET_TEMPLATES, _DET_TRT_PROFILE, _REC_TEMPLATES, _REC_TRT_PROFILE,
)
from auction_advisor.events import ScanSettings, ScanUpdate
from auction_advisor.scanner import ScanWorker
from auction_advisor.vision.cache import VisionCache


class TensorRtProfileTests(unittest.TestCase):
    def test_normalization_does_not_upcast_wide_crop(self):
        detector = object.__new__(Float32TextDetector)
        detector.limit_type = "min"
        detector.limit_side_len = 736
        detector.mean = detector.std = None
        op = detector.get_preprocess(400)
        crop = np.full((100, 400, 3), 128, dtype=np.uint8)
        normalized = op.normalize(op.resize(crop))
        self.assertEqual(normalized.shape, (736, 2944, 3))
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized[0, 0], 128 / 127.5 - 1, atol=1e-6)

    def test_trt_lookup_matches_rapidocr_per_channel_and_after_resize(self):
        detector = object.__new__(TrtTextDetector)
        detector.limit_type = "min"
        detector.mean = [0.4, 0.5, 0.6]
        detector.std = [0.25, 0.5, 0.75]
        ramp = np.arange(256, dtype=np.uint8)
        img = np.tile(np.stack((ramp, ramp[::-1], ramp ^ 127), axis=-1), (32, 1, 1))
        for limit in (32, 96):
            detector.limit_side_len = limit
            reference = Float32TextDetector.get_preprocess(detector, 256)
            fast = detector.get_preprocess(256)
            for crop in (img, img[:, ::2], img.astype(np.float32)):
                actual = fast(crop)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, reference(crop))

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

    def _session(self, templates, profile):
        session = object.__new__(TrtRtxInferSession)
        session.session = Mock()
        session._cpu_session = Mock()
        session.templates = templates
        session.min_shape = session._profile_shape(profile["nv_profile_min_shapes"])
        session.max_shape = session._profile_shape(profile["nv_profile_max_shapes"])
        session.cpu_retries = 0
        session._input_name = "x"
        session._output_names = ["y"]
        return session

    def test_detection_templates_preserve_origin_and_crop_probability_map(self):
        session = self._session(_DET_TEMPLATES, _DET_TRT_PROFILE)
        session.session.run.side_effect = lambda _, inputs: [inputs["x"][:, :1]]
        for h, w, expected in (
            (736, 2944, (736, 3072)), (736, 3008, (736, 3072)),
            (1472, 704, (1536, 736)), (960, 1600, (1088, 1920)),
        ):
            batch = np.ones((1, 3, h, w), dtype=np.float32)
            output = session(batch)[0]
            padded = session.session.run.call_args.args[1]["x"]
            self.assertEqual(padded.shape[2:], expected)
            self.assertFalse(padded[:, :, h:, :].any())
            self.assertFalse(padded[:, :, :, w:].any())
            np.testing.assert_array_equal(output, batch[:, :1])

    def test_recognition_trims_dummy_rows_and_padded_ctc_steps(self):
        session = self._session(_REC_TEMPLATES, _REC_TRT_PROFILE)
        for n, width, steps in ((1, 320, 40), (2, 324, 40), (5, 325, 41), (6, 480, 60)):
            rows = 1 if n == 1 else 6
            cols = 320 if width == 320 else 480
            logits = np.arange(rows * (cols // 8) * 2).reshape(rows, cols // 8, 2)
            session.session.run.return_value = [logits]
            result = session(np.ones((n, 3, 48, width), dtype=np.float32))[0]
            padded = session.session.run.call_args.args[1]["x"]
            self.assertEqual(padded.shape, (rows, 3, 48, cols))
            self.assertFalse(padded[n:].any())
            self.assertFalse(padded[:, :, :, width:].any())
            np.testing.assert_array_equal(result, logits[:n, :steps])

    def test_failed_or_oversized_input_uses_cpu_without_replacing_gpu(self):
        session = self._session(_REC_TEMPLATES, _REC_TRT_PROFILE)
        gpu, cpu = session.session, session._cpu_session
        gpu.run.side_effect = [EPFail("single run failed"), "gpu"]
        cpu.run.return_value = "cpu"
        valid = np.zeros((1, 3, 48, 320), dtype=np.float32)
        oversized = np.zeros((1, 3, 48, 2561), dtype=np.float32)
        partial = np.zeros((2, 3, 48, 325), dtype=np.float32)
        self.assertEqual(session(partial), "cpu")
        self.assertIs(cpu.run.call_args.args[1]["x"], partial)
        self.assertEqual(session(oversized), "cpu")
        self.assertEqual(session(valid), "gpu")
        self.assertIs(session.session, gpu)
        self.assertEqual(gpu.run.call_count, 2)
        self.assertEqual(session.cpu_retries, 2)

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from auction_advisor.vision.ocr import (
    Float32TextDetector, TextDetector, TrtRtxInferSession, TrtTextDetector,
    _DET_TEMPLATES, _DET_TRT_PROFILE, _REC_TEMPLATES, _REC_TRT_PROFILE, _build_trt_session,
)
from auction_advisor.events import ScanSettings, ScanUpdate
from auction_advisor.scanner import ScanWorker
from auction_advisor.vision.cache import VisionCache
from auction_advisor.vision.trt_pool import TrtSessionPool, _Sessions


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
        self._check_cpu_recovery(2 * 1024**3, [{}], worker_bytes=4 * 1024**3)

    def _check_cpu_recovery(self, private_bytes, frames, worker_bytes=0):
        gpu, cpu = Mock(cpu_retries=0, worker_private_bytes=lambda: worker_bytes), object()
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
        gpu.close.assert_called_once_with()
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
        session._model = "rec" if templates is _REC_TEMPLATES else "det"
        session.pool = self._pool()
        session._cpu_session = Mock()
        session.templates = templates
        session.min_shape = session._profile_shape(profile["nv_profile_min_shapes"])
        session.max_shape = session._profile_shape(profile["nv_profile_max_shapes"])
        session.cpu_retries = 0
        session._input_name = "x"
        session._output_names = ["y"]
        return session

    def _pool(self):
        pool = object.__new__(TrtSessionPool)
        pool._pipe = Mock()
        pool._pipe.poll.return_value = True
        pool._closed = False
        pool._ready = set()
        pool._pending = set()
        pool._retry_after = {}
        return pool

    def test_detection_templates_preserve_origin_and_crop_probability_map(self):
        session = self._session(_DET_TEMPLATES, _DET_TRT_PROFILE)
        pool = session.pool
        for h, w, expected in (
            (736, 2944, (736, 3072)), (736, 3008, (736, 3072)),
            (1472, 704, (1536, 736)), (960, 1600, (1088, 1920)),
        ):
            batch = np.ones((1, 3, h, w), dtype=np.float32)
            padded = pool._buffer = np.empty((1, 3, *expected), np.float32)
            pool._ready.add(("det", padded.shape))
            pool._pipe.recv.return_value = ("output", (1, 1, *expected))
            output = session(batch)[0]
            pool._pipe.send.assert_called_with(("run", ("det", padded.shape)))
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
            pool = session.pool
            padded = pool._buffer = np.empty((rows, 3, 48, cols), np.float32)
            pool._ready.add(("rec", padded.shape))
            pool._receive = Mock(return_value=logits)
            result = session(np.ones((n, 3, 48, width), dtype=np.float32))[0]
            pool._pipe.send.assert_called_with(("run", ("rec", padded.shape)))
            self.assertEqual(padded.shape, (rows, 3, 48, cols))
            self.assertFalse(padded[n:].any())
            self.assertFalse(padded[:, :, :, width:].any())
            np.testing.assert_array_equal(result, logits[:n, :steps])

    def test_pending_or_oversized_input_uses_cpu_then_switches_to_gpu(self):
        session = self._session(_REC_TEMPLATES, _REC_TRT_PROFILE)
        pool, cpu = session.pool, session._cpu_session
        pool._pipe.poll.return_value = False
        cpu.run.return_value = [np.ones((2, 60, 2))]
        oversized = np.zeros((1, 3, 48, 2561), dtype=np.float32)
        partial = np.zeros((2, 3, 48, 325), dtype=np.float32)
        key = ("rec", (6, 3, 48, 480))
        self.assertEqual(session(partial)[0].shape, (2, 41, 2))
        self.assertEqual(session(partial)[0].shape, (2, 41, 2))
        self.assertEqual(cpu.run.call_args.args[1]["x"].shape, (2, 3, 48, 480))
        self.assertIs(session(oversized), cpu.run.return_value)
        self.assertIs(cpu.run.call_args.args[1]["x"], oversized)
        pool._pipe.send.assert_called_once_with(("load", key))
        pool._pipe.poll.return_value = True
        pool._buffer = np.empty(key[1], np.float32)
        pool._pipe.recv.side_effect = [("ready", key, (key,)), ("output", (6, 60, 2))]
        self.assertEqual(session(partial)[0].shape, (2, 41, 2))
        self.assertEqual(session.cpu_retries, 3)

    def test_failed_warmup_backs_off_without_disabling_other_templates(self):
        pool = self._pool()
        key = ("rec", (1, 3, 48, 320))
        pool._pending.add(key)
        pool._pipe.recv.return_value = ("error", key, "unavailable", ())
        with self.assertLogs("auction_advisor.vision.trt_pool", level="WARNING"):
            self.assertIsNone(pool.run(*key, None))
        pool._pipe.send.assert_not_called()
        other = ("det", (1, 3, 736, 736))
        self.assertIsNone(pool.run(*other, None))
        pool._pipe.send.assert_called_once_with(("load", other))

    def test_lru_is_shared_and_sessions_never_switch_shape(self):
        build = Mock(side_effect=lambda *_: Mock())
        sessions = _Sessions(build, 2)
        a = ("rec", (1, 3, 48, 320))
        b = ("det", (1, 3, 736, 736))
        c = ("rec", (1, 3, 48, 480))
        sessions.load(a)
        sessions.load(b)
        first = sessions.ready[a]
        first.get_inputs.return_value = [Mock()]
        first.run.return_value = ["a"]
        self.assertEqual(sessions.run(a, np.zeros(a[1])), "a")
        sessions.load(c)
        self.assertEqual(list(sessions.ready), [a, c])
        self.assertIs(first, sessions.ready[a])
        self.assertIsNot(first, sessions.ready[c])

    def test_profile_and_warmup_use_only_the_requested_shape(self):
        shape = (1, 3, 48, 480)
        device = Mock(ep_name="TRT")
        with TemporaryDirectory() as root, patch("auction_advisor.vision.ocr._ort") as ort:
            gpu = ort.InferenceSession.return_value
            gpu.get_providers.return_value = ["TRT"]
            gpu.get_inputs.return_value = [Mock()]
            _build_trt_session("rec.onnx", shape, ep_device=device, cache_root=Path(root))
            opts = ort.SessionOptions.return_value.add_provider_for_devices.call_args.args[1]
            for bound in ("min", "opt", "max"):
                self.assertEqual(opts[f"nv_profile_{bound}_shapes"], "x:1x3x48x480")
            self.assertEqual(next(iter(gpu.run.call_args.args[1].values())).shape, shape)

    def test_worker_disconnect_closes_pool_and_keeps_cpu_available(self):
        pool = self._pool()
        pool._process = Mock()
        pool._pipe.send.side_effect = BrokenPipeError()
        with self.assertLogs("auction_advisor.vision.trt_pool", level="ERROR"):
            self.assertIsNone(pool.run("rec", (1, 3, 48, 320), None))
        self.assertIsNone(pool.run("rec", (1, 3, 48, 320), None))
        pool.close()
        pool._process.close.assert_called_once()

"""Unified ONNX Runtime OCR engine (det + rec only, cls removed).

Supports exactly three inference modes:
- CPU (default): CPUExecutionProvider
- DirectML: DmlExecutionProvider (A/I/N GPUs)
- TensorRT-RTX: NvTensorRTRTXExecutionProvider (NVIDIA RTX GPUs)
"""

import ctypes
import importlib.util
import logging
import re
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as _ort
import rapidocr_onnxruntime.utils.infer_engine as _rapid_ie
from rapidocr_onnxruntime import RapidOCR
from rapidocr_onnxruntime.ch_ppocr_det import TextDetector
from rapidocr_onnxruntime.ch_ppocr_det.utils import DBPostProcess
from rapidocr_onnxruntime.ch_ppocr_rec import TextRecognizer
from rapidocr_onnxruntime.ch_ppocr_rec.utils import CTCLabelDecode
from rapidocr_onnxruntime.main import (
    DEFAULT_CFG_PATH,
    CalRecBoxes,
    LoadImage,
    UpdateParameters,
    read_yaml,
    update_model_path,
)

from ..settings import OCR_CPU_THREADS, OCR_GPU_HELPER_THREADS
from .trt_pool import TrtSessionPool


logger = logging.getLogger(__name__)
_ACTIVE_DML_DEVICE_ID = 0
_TRT_RTX_REGISTERED = False
_TRT_RTX_EP_NAME = "NvTensorRTRTXExecutionProvider"

_DET_TRT_PROFILE = {
    "nv_profile_min_shapes": "x:1x3x32x32",
    "nv_profile_opt_shapes": "x:1x3x736x1280",
    "nv_profile_max_shapes": "x:1x3x2048x4096",
}
_REC_TRT_PROFILE = {
    "nv_profile_min_shapes": "x:1x3x48x32",
    "nv_profile_opt_shapes": "x:6x3x48x320",
    "nv_profile_max_shapes": "x:16x3x48x2560",
}

# RapidOCR normally resizes the short side to 736. Keep landscape and
# portrait buckets separate so narrow crops don't need a full-screen canvas.
_DET_TEMPLATES = tuple((1, 3, h, w) for h, w in (
    (736, 736), (736, 1024), (736, 1536), (736, 2048), (736, 3072), (736, 4096),
    (1024, 736), (1536, 736), (2048, 736),
    (1088, 1920), (1536, 2560), (2048, 4096),
))
_REC_TEMPLATES = tuple(
    (n, 3, 48, w) for n in (1, 6) for w in (320, 480, 640, 960, 1280, 1920, 2560)
)


def _install_dml_session_patch():
    """修补 RapidOCR 的 OrtInferSession 以支持 DirectML 多卡 device_id 与防显存飙升设置。"""
    if getattr(_rapid_ie.OrtInferSession, "_zzz_dml_patched", False):
        return
    orig_init_opts = _rapid_ie.OrtInferSession._init_sess_opts

    def _patched_init_opts(config):
        sess_opt = orig_init_opts(config)
        if config.get("use_dml"):
            sess_opt.enable_mem_pattern = False
            sess_opt.execution_mode = _ort.ExecutionMode.ORT_SEQUENTIAL
        return sess_opt

    def _patched_get_ep_list(self):
        cpu_opts = {"arena_extend_strategy": "kSameAsRequested"}
        ep_list = [(_rapid_ie.EP.CPU_EP.value, cpu_opts)]
        self.use_cuda = False
        self.use_directml = self._check_dml()
        if self.use_directml:
            ep_list.insert(
                0,
                (
                    _rapid_ie.EP.DIRECTML_EP.value,
                    {"device_id": int(_ACTIVE_DML_DEVICE_ID)},
                ),
            )
        return ep_list

    _rapid_ie.OrtInferSession._init_sess_opts = staticmethod(_patched_init_opts)
    _rapid_ie.OrtInferSession._get_ep_list = _patched_get_ep_list
    _rapid_ie.OrtInferSession._zzz_dml_patched = True


def _ensure_trt_rtx_registered():
    """注册 NVIDIA TensorRT-RTX EP 插件库，返回可用的 EP 设备列表。"""
    global _TRT_RTX_REGISTERED, _TRT_RTX_EP_NAME
    try:
        import onnxruntime_ep_nv_tensorrt_rtx as trt_ep
    except ImportError:
        return None, []

    ep_name = trt_ep.get_ep_name()
    _TRT_RTX_EP_NAME = ep_name
    if not _TRT_RTX_REGISTERED:
        _ort.register_execution_provider_library(ep_name, trt_ep.get_library_path())
        _TRT_RTX_REGISTERED = True
    ep_devs = [d for d in _ort.get_ep_devices() if d.ep_name == ep_name]
    return ep_name, ep_devs


def _is_trt_rtx_available() -> bool:
    try:
        return importlib.util.find_spec("onnxruntime_ep_nv_tensorrt_rtx") is not None
    except Exception:
        return False


def _short_gpu_name(full_name: str) -> str:
    short = full_name.strip()
    for prefix in (
        "NVIDIA GeForce ",
        "NVIDIA ",
        "AMD Radeon(TM) ",
        "AMD Radeon ",
        "Intel(R) ",
        "Intel ",
    ):
        if short.startswith(prefix):
            short = short[len(prefix) :]
            break
    short = re.sub(r"\s+Graphics$", "", short)
    return short[:18] if len(short) > 18 else short


def enumerate_nvidia_gpus():
    """通过 nvcuda.dll 枚举 NVIDIA 物理显卡。"""
    gpus = []
    try:
        cu = ctypes.WinDLL("nvcuda.dll")
        if cu.cuInit(0) != 0:
            return gpus
        cnt = ctypes.c_int(0)
        if cu.cuDeviceGetCount(ctypes.byref(cnt)) != 0:
            return gpus
        for idx in range(cnt.value):
            buf = ctypes.create_string_buffer(256)
            if cu.cuDeviceGetName(buf, 256, idx) == 0:
                full_name = buf.value.decode("utf-8", errors="replace").strip()
            else:
                full_name = f"NVIDIA GPU {idx}"
            gpus.append(
                {
                    "id": idx,
                    "full_name": full_name,
                    "short_name": _short_gpu_name(full_name),
                }
            )
    except Exception:
        pass
    return gpus


def enumerate_ocr_gpus(dxgi_gpus=None):
    """枚举 DirectML 与 TensorRT-RTX 显卡选项，供界面设备菜单选择。"""
    dml_ready = "DmlExecutionProvider" in _ort.get_available_providers()
    trt_ready = _is_trt_rtx_available()

    gpus = []
    for g in dxgi_gpus or []:
        gpus.append(
            {
                "backend": "dml",
                "id": g["id"],
                "spec": f"dml:{g['id']}",
                "full_name": g["full_name"],
                "short_name": g["short_name"],
                "vram_mb": g.get("vram_mb", 0),
                "ep_ready": dml_ready,
            }
        )

    for g in enumerate_nvidia_gpus():
        gpus.append(
            {
                "backend": "trt_rtx",
                "id": g["id"],
                "spec": f"trt_rtx:{g['id']}",
                "full_name": g["full_name"],
                "short_name": g["short_name"],
                "vram_mb": 0,
                "ep_ready": trt_ready,
            }
        )
    return gpus


def _build_trt_session(model_path, shape, *, ep_device, cache_root):
    # A session must never alternate shapes, even after both have warmed up.
    dims = "x".join(map(str, shape))
    cache_dir = cache_root / Path(model_path).stem / dims
    cache_dir.mkdir(parents=True, exist_ok=True)
    so = _ort.SessionOptions()
    so.intra_op_num_threads = OCR_GPU_HELPER_THREADS
    so.inter_op_num_threads = 1
    opts = {f"nv_profile_{bound}_shapes": f"x:{dims}" for bound in ("min", "opt", "max")}
    opts["nv_runtime_cache_path"] = str(cache_dir)
    so.add_provider_for_devices([ep_device], opts)
    session = _ort.InferenceSession(model_path, sess_options=so)
    session.disable_fallback()
    if ep_device.ep_name not in session.get_providers():
        raise RuntimeError("TensorRT-RTX 执行提供程序未启用")
    session.run(None, {session.get_inputs()[0].name: np.zeros(shape, dtype=np.float32)})
    return session


class TrtRtxInferSession:
    """兼容 RapidOCR OrtInferSession 的 TensorRT-RTX 推理会话。"""

    def __init__(
        self,
        model_path: str,
        pool,
        profile_opts: dict[str, str],
        *,
        model: str,
        templates: tuple,
    ):
        self.pool = pool
        self._model = model
        # CPU is immediately available for metadata and for misses during warm-up.
        so = _ort.SessionOptions()
        so.intra_op_num_threads = OCR_CPU_THREADS
        so.inter_op_num_threads = 1
        self._cpu_session = _ort.InferenceSession(
            model_path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._cpu_session.get_inputs()[0].name
        self._output_names = [o.name for o in self._cpu_session.get_outputs()]
        self.cpu_retries = 0
        self.min_shape = self._profile_shape(profile_opts["nv_profile_min_shapes"])
        self.max_shape = self._profile_shape(profile_opts["nv_profile_max_shapes"])
        self.templates = templates

    @staticmethod
    def _profile_shape(option):
        return tuple(map(int, option.split(":", 1)[1].split("x")))

    def _template(self, shape):
        if len(shape) != 4 or not all(
            low <= size <= high for low, size, high in zip(self.min_shape, shape, self.max_shape)
        ):
            return None
        n, _, h, w = shape
        return min(
            (t for t in self.templates if n <= t[0] and h <= t[2] and w <= t[3]),
            key=lambda t: t[0] * t[2] * t[3], default=None,
        )

    def __call__(self, batch: np.ndarray) -> list[np.ndarray]:
        template = self._template(batch.shape)
        if template is None:
            logger.warning("TensorRT-RTX 输入超出模板范围 | input=%s", batch.shape)
            self.cpu_retries += 1
            inputs = {self._input_name: np.ascontiguousarray(batch, dtype=np.float32)}
            return self._cpu_session.run(self._output_names, inputs)

        n, _, h, w = batch.shape
        output = self.pool.run(self._model, template, batch)
        if output is None:
            # Keep the same spatial padding during warm-up. Unpadded CPU crops
            # can change detection boxes and recognition results cached by VisionCache.
            self.cpu_retries += 1
            if batch.shape[2:] == template[2:]:
                padded = np.ascontiguousarray(batch, dtype=np.float32)
            else:
                padded = np.zeros((n, *template[1:]), dtype=np.float32)
                padded[:, :, :h, :w] = batch
            output = self._cpu_session.run(self._output_names, {self._input_name: padded})[0]
        if output.ndim == 4:
            return [output[:n, :, :h, :w]]
        # PP-OCRv4 rec: ceil(w / 4), then floor division by 2.
        return [output[:n, :(w + 3) // 8, :]]

    def have_key(self, key: str = "character") -> bool:
        return key in self._cpu_session.get_modelmeta().custom_metadata_map

    def get_character_list(self, key: str = "character") -> list[str]:
        val = self._cpu_session.get_modelmeta().custom_metadata_map.get(key, "")
        return val.splitlines()


class Float32TextDetector(TextDetector):
    def get_preprocess(self, max_wh):
        op = super().get_preprocess(max_wh)
        # RapidOCR 1.4.4 builds float64 vectors, promoting the entire resized image.
        op.mean = op.mean.astype(np.float32)
        op.std = op.std.astype(np.float32)
        return op


class TrtTextDetector(Float32TextDetector):
    def get_preprocess(self, max_wh):
        op = super().get_preprocess(max_wh)
        # Apply RapidOCR's exact per-channel normalization to the 256 possible
        # pixel values instead of evaluating it over several million pixels.
        levels = np.arange(256, dtype=np.uint8).reshape(256, 1, 1)
        lut = op.normalize(np.repeat(levels, 3, axis=2))

        def preprocess(img):
            if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
                return op(img)
            resized = op.resize(img)
            if resized is None:
                return None
            # The session already materializes a contiguous NCHW buffer.
            return op.permute(cv2.LUT(resized, lut))[None]

        return preprocess

    def __call__(self, img):
        if img is None or self.limit_type != "min":
            return super().__call__(img)
        height, width = img.shape[:2]
        max_height, max_width = self.infer.max_shape[2:]
        short = min(height, width)
        original_limit = self.limit_side_len
        if not short or height > max_height or width > max_width:
            return super().__call__(img)
        # RapidOCR scales the short side up, then rounds both dimensions to a multiple of 32.
        fit = min(short * max_height // height, short * max_width // width)
        if original_limit <= fit:
            return super().__call__(img)
        self.limit_side_len = max(32, fit // 32 * 32)
        try:
            return super().__call__(img)
        finally:
            self.limit_side_len = original_limit


def _build_detector_with_session(config: dict, session) -> TextDetector:
    det = object.__new__(TrtTextDetector)
    det.limit_side_len = config.get("limit_side_len")
    det.limit_type = config.get("limit_type")
    det.mean = config.get("mean")
    det.std = config.get("std")
    det.preprocess_op = None
    det.postprocess_op = DBPostProcess(
        thresh=config.get("thresh", 0.3),
        box_thresh=config.get("box_thresh", 0.5),
        max_candidates=config.get("max_candidates", 1000),
        unclip_ratio=config.get("unclip_ratio", 1.6),
        use_dilation=config.get("use_dilation", True),
        score_mode=config.get("score_mode", "fast"),
    )
    det.infer = session
    return det


def _build_recognizer_with_session(config: dict, session) -> TextRecognizer:
    rec = object.__new__(TextRecognizer)
    rec.session = session
    character = session.get_character_list() if session.have_key() else None
    rec.postprocess_op = CTCLabelDecode(
        character=character, character_path=config.get("rec_keys_path", None)
    )
    rec.rec_batch_num = config["rec_batch_num"]
    rec.rec_image_shape = config["rec_img_shape"]
    return rec


class SlimRapidOCR(RapidOCR):
    """精简版 RapidOCR：仅加载 det + rec，彻底跳过并移除 cls 方向分类器。"""

    def __init__(self, *, det_session=None, rec_session=None, **kwargs):
        config = update_model_path(read_yaml(DEFAULT_CFG_PATH))
        kwargs["use_cls"] = False
        config = UpdateParameters()(config, **kwargs)

        global_config = config["Global"]
        self.print_verbose = global_config["print_verbose"]
        self.text_score = global_config["text_score"]
        self.min_height = global_config["min_height"]
        self.width_height_ratio = global_config["width_height_ratio"]

        self.use_det = global_config["use_det"]
        self.text_det = (
            _build_detector_with_session(config["Det"], det_session)
            if det_session is not None
            else Float32TextDetector(config["Det"])
        )

        self.use_cls = False
        self.text_cls = None

        self.use_rec = global_config["use_rec"]
        self.text_rec = (
            _build_recognizer_with_session(config["Rec"], rec_session)
            if rec_session is not None
            else TextRecognizer(config["Rec"])
        )

        self.load_img = LoadImage()
        self.max_side_len = global_config["max_side_len"]
        self.min_side_len = global_config["min_side_len"]
        self.cal_rec_boxes = CalRecBoxes()

    @property
    def cpu_retries(self):
        return sum(getattr(session, "cpu_retries", 0)
                   for session in (self.text_det.infer, self.text_rec.session))

    def close(self):
        if isinstance(self.text_det.infer, TrtRtxInferSession):
            self.text_det.infer.pool.close()

    def worker_private_bytes(self):
        if isinstance(self.text_det.infer, TrtRtxInferSession):
            return self.text_det.infer.pool.private_bytes()
        return 0


def _find_gpu_short(gpu_list, backend: str, gid: int, prefix: str) -> str:
    for g in gpu_list or []:
        if g.get("backend") == backend and g.get("id") == gid:
            return f"{prefix}{gid}:{g['short_name']}"
    return f"{prefix}{gid}"


def create_ocr_engine(
    models,
    device_spec: str = "cpu",
    gpu_list=None,
):
    """创建统一 ONNX Runtime OCR 实例（仅 det + rec，无 cls），仅保留三种模式：
    - 'cpu' (默认): CPUExecutionProvider (固定 4 线程)
    - 'dml' / 'dml:N': DmlExecutionProvider (det + rec 均走 DirectML GPU)
    - 'trt_rtx' / 'trt_rtx:N': NvTensorRTRTXExecutionProvider (TensorRT-RTX)
    """

    global _ACTIVE_DML_DEVICE_ID
    started = time.perf_counter()
    _install_dml_session_patch()
    model_paths = models.options()
    spec = (device_spec or "cpu").strip().lower()
    logger.info("初始化 OCR 引擎 | device=%s (det+rec, 无cls)", spec)

    if spec in ("gpu", "dml"):
        spec = "dml:0"
    elif spec.startswith("gpu:"):
        spec = "dml:" + spec.split(":", 1)[1]
    elif spec in ("trt", "trt_rtx", "tensorrt-rtx"):
        spec = "trt_rtx:0"

    if spec.startswith("trt_rtx:"):
        try:
            gid = int(spec.split(":", 1)[1])
        except Exception:
            gid = 0
        g_short = _find_gpu_short(gpu_list, "trt_rtx", gid, "TRT-RTX")
        pool = None
        try:
            ep_name, ep_devs = _ensure_trt_rtx_registered()
            if ep_name and len(ep_devs) > gid >= 0:
                det_path = Path(model_paths["det_model_path"]).resolve()
                assets_root = det_path.parents[1] if len(det_path.parents) > 1 else Path("assets")
                pool = TrtSessionPool(
                    gid, {"det": model_paths["det_model_path"], "rec": model_paths["rec_model_path"]},
                    assets_root / "trt_rtx_cache" / f"gpu{gid}",
                    max_elements=max(int(np.prod(t)) for t in _DET_TEMPLATES),
                )
                det_sess = TrtRtxInferSession(
                    model_paths["det_model_path"], pool, _DET_TRT_PROFILE, model="det", templates=_DET_TEMPLATES,
                )
                rec_sess = TrtRtxInferSession(
                    model_paths["rec_model_path"], pool, _REC_TRT_PROFILE, model="rec", templates=_REC_TEMPLATES,
                )
                ocr = SlimRapidOCR(
                    det_session=det_sess,
                    rec_session=rec_sess,
                    **model_paths,
                )
                logger.info("OCR 引擎就绪 | backend=%s 按需后台预热", g_short)
                return ocr, g_short, True, None
        except Exception as error:
            if pool is not None:
                pool.close()
            logger.warning("TensorRT-RTX 初始化异常，将回退 CPU: %s", error)
        ocr_fb = SlimRapidOCR(
            intra_op_num_threads=OCR_CPU_THREADS,
            inter_op_num_threads=1,
            **model_paths,
        )
        msg = f"{g_short} TensorRT-RTX 不可用，已自动回退 CPU 模式"
        logger.warning("%s (耗时=%.1fms)", msg, (time.perf_counter() - started) * 1000.0)
        return ocr_fb, "CPU(回退)", False, msg

    if spec.startswith("dml:"):
        try:
            gid = int(spec.split(":", 1)[1])
        except Exception:
            gid = 0
        g_short = _find_gpu_short(gpu_list, "dml", gid, "DML")
        try:
            if "DmlExecutionProvider" in _ort.get_available_providers():
                _ACTIVE_DML_DEVICE_ID = gid
                ocr = SlimRapidOCR(
                    det_use_dml=True,
                    rec_use_dml=True,
                    intra_op_num_threads=OCR_GPU_HELPER_THREADS,
                    inter_op_num_threads=1,
                    **model_paths,
                )
                ocr(np.zeros((64, 64, 3), dtype=np.uint8))
                det_provs = ocr.text_det.infer.session.get_providers()
                rec_provs = ocr.text_rec.session.session.get_providers()
                if "DmlExecutionProvider" in det_provs and "DmlExecutionProvider" in rec_provs:
                    elapsed = (time.perf_counter() - started) * 1000.0
                    logger.info(
                        "OCR 引擎就绪 | backend=%s (ORT DirectML det + rec) 耗时=%.1fms",
                        g_short,
                        elapsed,
                    )
                    return ocr, g_short, True, None
        except Exception as error:
            logger.warning("DirectML 初始化异常，将回退 CPU: %s", error)
        ocr_fb = SlimRapidOCR(
            intra_op_num_threads=OCR_CPU_THREADS,
            inter_op_num_threads=1,
            **model_paths,
        )
        msg = f"{g_short} 不支持 DirectML 加速，已自动回退 CPU 模式"
        logger.warning("%s (耗时=%.1fms)", msg, (time.perf_counter() - started) * 1000.0)
        return ocr_fb, "CPU(回退)", False, msg

    ocr_cpu = SlimRapidOCR(
        intra_op_num_threads=OCR_CPU_THREADS,
        inter_op_num_threads=1,
        **model_paths,
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    label = f"CPU({OCR_CPU_THREADS}核)"
    logger.info("OCR 引擎就绪 | backend=%s (ORT CPU) 耗时=%.1fms", label, elapsed)
    return ocr_cpu, label, False, None

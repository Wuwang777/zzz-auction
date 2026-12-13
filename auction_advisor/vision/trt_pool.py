"""Fixed-profile TRT sessions. Only the scanner thread calls the parent API."""

import logging
import multiprocessing
import time
from collections import OrderedDict

import numpy as np

from ..windows import process_private_bytes


logger = logging.getLogger(__name__)


class _Sessions:
    def __init__(self, build, capacity):
        self.build = build
        self.capacity = capacity
        self.ready = OrderedDict()

    def load(self, key):
        if len(self.ready) >= self.capacity:
            self.ready.popitem(last=False)
        self.ready[key] = self.build(*key)

    def run(self, key, batch):
        self.ready.move_to_end(key)
        session = self.ready[key]
        return session.run(None, {session.get_inputs()[0].name: batch})[0]


def _worker(pipe, buffer, device_id, models, cache_root, capacity):
    # ORT construction holds the Python GIL for seconds, even in a background
    # thread. Keep both compilation and the resulting native sessions here.
    from .ocr import _build_trt_session, _ensure_trt_rtx_registered

    with pipe:
        try:
            _, devices = _ensure_trt_rtx_registered()
            device = devices[device_id]
        except Exception as error:
            pipe.send(("failed", str(error)))
            return

        def build(model, shape):
            return _build_trt_session(models[model], shape, ep_device=device, cache_root=cache_root)

        sessions = _Sessions(build, capacity)
        while True:
            try:
                command, key = pipe.recv()
            except EOFError:
                break
            if command == "stop":
                break
            try:
                if command == "load":
                    sessions.load(key)
                    pipe.send(("ready", key, tuple(sessions.ready)))
                else:
                    batch = np.ndarray(key[1], np.float32, buffer=buffer)
                    output = sessions.run(key, batch)
                    # The call is synchronous. Reuse the input storage for the result.
                    np.ndarray(output.shape, np.float32, buffer=buffer)[:] = output
                    pipe.send(("output", output.shape))
                    del output
            except MemoryError:
                pipe.send(("oom",))
                break
            except Exception as error:
                pipe.send(("error", key, str(error), tuple(sessions.ready)))
        sessions.ready.clear()


class TrtSessionPool:
    def __init__(self, device_id, models, cache_root, max_elements, capacity=16):
        ctx = multiprocessing.get_context("spawn")
        self._buffer = ctx.RawArray("f", max_elements)
        self._pipe, child = ctx.Pipe()
        self._process = ctx.Process(
            target=_worker, name="trt-ocr", daemon=True,
            args=(child, self._buffer, device_id, models, cache_root, capacity),
        )
        self._ready = set()
        self._pending = set()
        self._retry_after = {}
        self._closed = False
        self._process.start()
        child.close()

    def private_bytes(self):
        if self._closed:
            return 0
        return process_private_bytes(self._process.sentinel) or 0

    def _receive(self):
        message = self._pipe.recv()
        status = message[0]
        if status == "oom":
            raise MemoryError("TensorRT-RTX 后台进程内存不足")
        if status == "failed":
            raise OSError(message[1])
        if status == "output":
            return np.ndarray(message[1], np.float32, buffer=self._buffer).copy()
        key = message[1]
        self._pending.discard(key)
        self._ready = set(message[-1])
        if status == "error":
            self._retry_after[key] = time.monotonic() + 60
            logger.warning("TRT-RTX 模板失败，暂用 CPU | 模板=%s 错误=%s", key, message[2])
        else:
            logger.info("TRT-RTX 模板就绪 | 模板=%s 会话数=%d", key, len(self._ready))
        return None

    def run(self, model, template, batch):
        if self._closed:
            return None
        key = (model, template)
        try:
            while self._pending and self._pipe.poll():
                self._receive()
            if time.monotonic() < self._retry_after.get(key, 0):
                return None
            if key not in self._ready and key not in self._pending:
                self._pipe.send(("load", key))
                self._pending.add(key)
            # The worker cannot serve even a ready template while compiling.
            if self._pending:
                return None
            padded = np.ndarray(template, np.float32, buffer=self._buffer)
            if batch.shape != template:
                padded.fill(0)
            n, _, h, w = batch.shape
            padded[:n, :, :h, :w] = batch
            self._pipe.send(("run", key))
            if not self._pipe.poll(5):
                raise TimeoutError("TRT-RTX 推理超时")
            return self._receive()
        except (EOFError, OSError) as error:
            logger.error("TRT-RTX 进程不可用，改用 CPU | %s", error)
            self.close()
            return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if not self._pending:
                self._pipe.send(("stop", None))
                self._process.join(timeout=1)
        except (OSError, EOFError):
            pass
        finally:
            self._pipe.close()
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1)
            self._process.close()
            self._buffer = None
            self._pending.clear()
            self._ready.clear()

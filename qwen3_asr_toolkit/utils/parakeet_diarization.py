"""Live speaker diarization with parakeet.cpp (NVIDIA Nemotron-3-Diarization).

The library is loaded the way LocalAI loads it: libparakeet's C API through
ctypes. One model is loaded once and shared by every live stream; each stream
is one microphone, diarized in NeMo's cache-aware streaming mode so its speaker
numbers stay the same for the whole stream.

A parakeet context must not be used from two threads at once, so every call
into the library runs on one worker thread (`Diarizer.call`). The number of
streams open at once is capped: past it, a stream is refused (`DiarizationBusy`)
rather than taking GPU memory from the speech recognizer beside it.

Configured with PARAKEET_LIB (libparakeet.so), PARAKEET_DIAR_MODEL (the
diarization GGUF) and PARAKEET_DIAR_MAX_STREAMS (default 8).
"""

import atexit
import concurrent.futures
import ctypes
import os
import threading
from typing import Callable, Dict, List, Optional

import numpy as np

SAMPLE_RATE = 16000

# The model card's latency presets: (chunk + look-ahead) x 80 ms of audio is
# buffered before a chunk is diarized.
LATENCIES: Dict[str, int] = {"model": 0, "low": 1, "very_low": 2, "ultra_low": 3}
LATENCY_SECONDS: Dict[str, float] = {"model": 21.12, "low": 1.04, "very_low": 0.64, "ultra_low": 0.32}

DEFAULT_MAX_STREAMS = 8

_MODEL_KIND_DIARIZATION = 2


class DiarizationUnavailable(Exception):
    """Diarization is not configured here, or its library or model could not be loaded."""


class DiarizationBusy(Exception):
    """As many streams are open as are allowed."""


class _Segment(ctypes.Structure):
    _fields_ = [("speaker", ctypes.c_int), ("start", ctypes.c_float), ("end", ctypes.c_float)]


_SegmentArray = ctypes.POINTER(_Segment)


def _declare(lib: ctypes.CDLL) -> None:
    lib.parakeet_capi_load.argtypes = [ctypes.c_char_p]
    lib.parakeet_capi_load.restype = ctypes.c_void_p
    lib.parakeet_capi_load_error.argtypes = []
    lib.parakeet_capi_load_error.restype = ctypes.c_char_p
    lib.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_last_error.restype = ctypes.c_char_p
    lib.parakeet_capi_model_kind.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_model_kind.restype = ctypes.c_int
    lib.parakeet_capi_free.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_free.restype = None
    lib.parakeet_capi_diarize_stream_begin_latency.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.parakeet_capi_diarize_stream_begin_latency.restype = ctypes.c_void_p
    lib.parakeet_capi_diarize_stream_feed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_SegmentArray),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.parakeet_capi_diarize_stream_feed.restype = ctypes.c_int
    lib.parakeet_capi_diarize_stream_active.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SegmentArray),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.parakeet_capi_diarize_stream_active.restype = ctypes.c_int
    lib.parakeet_capi_diarize_stream_time.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_diarize_stream_time.restype = ctypes.c_float
    lib.parakeet_capi_free_diar_segments.argtypes = [_SegmentArray]
    lib.parakeet_capi_free_diar_segments.restype = None
    lib.parakeet_capi_diarize_stream_free.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_diarize_stream_free.restype = None


def _shutdown_backend(lib: ctypes.CDLL) -> Optional[Callable[[], None]]:
    """pk::shutdown_backend(), which the C API does not export under a C name.

    The process-wide compute backend holds GPU buffers. Left to static
    destruction, it is freed after the CUDA driver's own exit handler, which
    aborts the process ("CUDA error: driver shutting down"); parakeet.cpp's CLI
    and server call this before they return, and so does `Diarizer.close`.
    """
    try:
        fn = getattr(lib, "_ZN2pk16shutdown_backendEv")
    except AttributeError:
        return None
    fn.argtypes = []
    fn.restype = None
    return fn


def _text(value: Optional[bytes]) -> str:
    return value.decode("utf-8", "replace") if value else ""


class Diarizer:
    """The diarization model, loaded once, and the one thread that uses it."""

    def __init__(self, lib_path: str, model_path: str, max_streams: int = DEFAULT_MAX_STREAMS) -> None:
        try:
            lib = ctypes.CDLL(lib_path)
            _declare(lib)
        except (OSError, AttributeError) as exc:
            raise DiarizationUnavailable(f"libparakeet could not be loaded from {lib_path}: {exc}")

        self._lib = lib
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="parakeet-diarize"
        )
        self._slots = threading.BoundedSemaphore(max(1, max_streams))
        self.max_streams = max(1, max_streams)

        ctx = self.call(lambda: lib.parakeet_capi_load(model_path.encode())).result()
        if not ctx:
            self._executor.shutdown(wait=False)
            raise DiarizationUnavailable(
                f"the diarization model could not be loaded from {model_path}: "
                f"{_text(lib.parakeet_capi_load_error())}"
            )
        if lib.parakeet_capi_model_kind(ctx) != _MODEL_KIND_DIARIZATION:
            self.call(lambda: lib.parakeet_capi_free(ctx)).result()
            self._executor.shutdown(wait=False)
            raise DiarizationUnavailable(f"{model_path} is not a diarization model")
        self._ctx: Optional[int] = ctx
        self._streams: "set[DiarStream]" = set()
        self._shutdown = _shutdown_backend(lib)
        # Python's exit handlers run before the C ones that take the driver down.
        atexit.register(self.close)

    def close(self) -> None:
        """Frees every stream, the model and the GPU backend, on the library's
        thread; safe to call again. The process is done diarizing after it."""

        def free_all() -> None:
            for stream in list(self._streams):
                stream.close()
            ctx, self._ctx = self._ctx, None
            if ctx:
                self._lib.parakeet_capi_free(ctx)
                if self._shutdown:
                    self._shutdown()

        if self._ctx is None:
            return
        try:
            future = self.call(free_all)
        except RuntimeError:
            # At exit, concurrent.futures has already shut the executor down
            # (before atexit handlers run) and joined its thread: nothing else
            # uses the library now, so it is freed here, while the driver lives.
            free_all()
            return
        try:
            future.result()
        finally:
            self._executor.shutdown(wait=True)

    @classmethod
    def from_env(cls) -> "Diarizer":
        lib_path = os.getenv("PARAKEET_LIB", "").strip()
        model_path = os.getenv("PARAKEET_DIAR_MODEL", "").strip()
        if not lib_path or not model_path:
            raise DiarizationUnavailable("PARAKEET_LIB and PARAKEET_DIAR_MODEL are not set")
        max_streams = int(os.getenv("PARAKEET_DIAR_MAX_STREAMS", str(DEFAULT_MAX_STREAMS)))
        return cls(lib_path, model_path, max_streams)

    def call(self, fn: Callable[[], object]) -> concurrent.futures.Future:
        """Runs `fn` on the library's one thread."""
        return self._executor.submit(fn)

    def open(self, latency: str = "low") -> "DiarStream":
        """A new stream (one microphone), from the library's thread: call it there, via `call`."""
        if latency not in LATENCIES:
            raise ValueError(f"unknown latency {latency!r}")
        if self._ctx is None:
            raise DiarizationUnavailable("diarization is closed")
        if not self._slots.acquire(blocking=False):
            raise DiarizationBusy(f"{self.max_streams} diarization streams are open")
        handle = self._lib.parakeet_capi_diarize_stream_begin_latency(self._ctx, LATENCIES[latency])
        if not handle:
            self._slots.release()
            raise DiarizationUnavailable(
                f"a diarization stream could not begin: {_text(self._lib.parakeet_capi_last_error(self._ctx))}"
            )
        stream = DiarStream(self, handle, latency)
        self._streams.add(stream)
        return stream

    def _release(self, stream: "DiarStream") -> None:
        self._streams.discard(stream)
        self._slots.release()


class DiarStream:
    """One microphone's diarization. Its methods run on the library's thread (`Diarizer.call`)."""

    def __init__(self, diarizer: Diarizer, handle: int, latency: str) -> None:
        self._diarizer = diarizer
        self._lib = diarizer._lib
        self._handle: Optional[int] = handle
        self.latency = latency

    def feed(self, pcm: np.ndarray, is_last: bool = False) -> List[Dict[str, float]]:
        """Feeds float32 PCM at 16 kHz; the segments that ended since the last feed."""
        if self._handle is None:
            raise RuntimeError("the stream is closed")
        samples = np.ascontiguousarray(pcm, dtype=np.float32)
        out = _SegmentArray()
        n_out = ctypes.c_int(0)
        rc = self._lib.parakeet_capi_diarize_stream_feed(
            self._handle,
            samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(samples.size),
            1 if is_last else 0,
            ctypes.byref(out),
            ctypes.byref(n_out),
        )
        if rc != 0:
            raise RuntimeError(
                f"diarization failed: {_text(self._lib.parakeet_capi_last_error(self._diarizer._ctx))}"
            )
        return self._take(out, n_out.value)

    def active(self) -> List[Dict[str, float]]:
        """Who is speaking now: the segments still open, ending at `time()`."""
        if self._handle is None:
            return []
        out = _SegmentArray()
        n_out = ctypes.c_int(0)
        if self._lib.parakeet_capi_diarize_stream_active(self._handle, ctypes.byref(out), ctypes.byref(n_out)) != 0:
            return []
        return self._take(out, n_out.value)

    def time(self) -> float:
        """Seconds of the stream diarized so far."""
        if self._handle is None:
            return 0.0
        return float(self._lib.parakeet_capi_diarize_stream_time(self._handle))

    def close(self) -> None:
        """Frees the stream and its slot; safe to call again."""
        handle, self._handle = self._handle, None
        if handle is not None:
            self._lib.parakeet_capi_diarize_stream_free(handle)
            self._diarizer._release(self)

    def _take(self, out, n: int) -> List[Dict[str, float]]:
        segments = [
            {"speaker": int(out[i].speaker), "start": round(float(out[i].start), 3), "end": round(float(out[i].end), 3)}
            for i in range(n)
        ]
        if n:
            self._lib.parakeet_capi_free_diar_segments(out)
        return segments


def pcm16_to_float(data: bytes) -> np.ndarray:
    """s16le mono PCM to the float32 samples the library takes."""
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0

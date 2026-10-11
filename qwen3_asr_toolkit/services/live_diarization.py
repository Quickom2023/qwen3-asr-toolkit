"""One microphone's live diarization over a WebSocket (`/voiceprints/diarize/stream`).

The client sends the microphone's audio as binary frames — 16 kHz mono s16le
PCM, in pieces of any size — and `{"type": "end"}` when it is done. The server
answers:

    {"type": "ready", "sample_rate": 16000, "latency": "low", "latency_seconds": 1.04}
    {"type": "diarization", "time": 12.3,
     "ended": [{"speaker": 0, "start": 4.1, "end": 9.8}],
     "active": [{"speaker": 1, "start": 10.2, "end": 12.3}]}
    {"type": "done"}

`time` is how much of the stream is diarized (it trails the audio by the
latency); times are seconds from the stream's start; speaker numbers stay the
same for the whole stream. A `diarization` message is sent when a segment
ended or who is speaking changed.

It closes with 4401 for a wrong API key, 4400 for a bad request, 4503 when
diarization is not available here and 4429 when as many streams are open as
are allowed: the client goes on without diarization.
"""

import asyncio
import json
import logging
from typing import Callable, Dict, List, Optional

import numpy as np

from qwen3_asr_toolkit.utils.parakeet_diarization import (
    LATENCIES,
    LATENCY_SECONDS,
    SAMPLE_RATE,
    DiarizationBusy,
    DiarizationUnavailable,
    pcm16_to_float,
)

logger = logging.getLogger(__name__)

CLOSE_BAD_REQUEST = 4400
CLOSE_UNAUTHORIZED = 4401
CLOSE_BUSY = 4429
CLOSE_UNAVAILABLE = 4503


def _speakers(segments: List[Dict[str, float]]) -> List[int]:
    return sorted({segment["speaker"] for segment in segments})


async def run_session(websocket, get_diarizer: Callable[[], object], latency: str) -> None:
    """Serves one stream on an accepted `websocket` until the client ends it or goes."""
    if latency not in LATENCIES:
        await websocket.close(code=CLOSE_BAD_REQUEST, reason=f"latency must be one of {sorted(LATENCIES)}")
        return

    try:
        # The first stream loads the model, which takes seconds: not on the
        # event loop, so the service's other requests are not held up.
        diarizer = await asyncio.to_thread(get_diarizer)
        stream = await asyncio.wrap_future(diarizer.call(lambda: diarizer.open(latency)))
    except DiarizationUnavailable as exc:
        await websocket.close(code=CLOSE_UNAVAILABLE, reason=str(exc)[:120])
        return
    except DiarizationBusy as exc:
        await websocket.close(code=CLOSE_BUSY, reason=str(exc)[:120])
        return

    async def on_worker(fn):
        return await asyncio.wrap_future(diarizer.call(fn))

    try:
        await websocket.send_json(
            {
                "type": "ready",
                "sample_rate": SAMPLE_RATE,
                "latency": latency,
                "latency_seconds": LATENCY_SECONDS[latency],
            }
        )

        # An odd byte waits for its other half: a sample is never split.
        carry = b""
        speaking: List[int] = []

        async def feed(pcm: np.ndarray, is_last: bool) -> None:
            nonlocal speaking
            ended, active, time = await on_worker(
                lambda: (stream.feed(pcm, is_last), stream.active(), stream.time())
            )
            now = _speakers(active)
            if ended or now != speaking:
                speaking = now
                await websocket.send_json(
                    {"type": "diarization", "time": round(time, 3), "ended": ended, "active": active}
                )

        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return

            data: Optional[bytes] = message.get("bytes")
            if data is not None:
                data = carry + data
                whole = len(data) - len(data) % 2
                carry = data[whole:]
                if whole:
                    await feed(pcm16_to_float(data[:whole]), False)
                continue

            text = message.get("text")
            try:
                said = json.loads(text) if text else {}
            except ValueError:
                said = {}
            if isinstance(said, dict) and said.get("type") == "end":
                await feed(np.zeros(0, dtype=np.float32), True)
                await websocket.send_json({"type": "done"})
                await websocket.close(code=1000)
                return
            await websocket.close(code=CLOSE_BAD_REQUEST, reason='send audio frames or {"type": "end"}')
            return
    except Exception as exc:
        if exc.__class__.__name__ != "WebSocketDisconnect":
            logger.exception("live diarization failed")
            try:
                await websocket.close(code=1011, reason="diarization failed")
            except Exception:
                pass
    finally:
        await on_worker(stream.close)

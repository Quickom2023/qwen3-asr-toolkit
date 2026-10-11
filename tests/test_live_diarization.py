import concurrent.futures
import os
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import qwen3_asr_toolkit.api_server as api_server
from qwen3_asr_toolkit.utils.parakeet_diarization import (
    DiarizationBusy,
    DiarizationUnavailable,
    Diarizer,
    pcm16_to_float,
)

KEY = "test-key"
PATH = "/voiceprints/diarize/stream"


class FakeStream:
    """Says speaker 0 ends at 1 s of audio, and speaker 1 is speaking after."""

    def __init__(self, owner):
        self.owner = owner
        self.samples = 0
        self.fed = []
        self.closed = 0
        self.said_end = False

    def feed(self, pcm, is_last=False):
        assert pcm.dtype == np.float32
        self.fed.append(pcm.copy())
        before = self.samples
        self.samples += pcm.size
        ended = []
        if before < 16000 <= self.samples:
            ended.append({"speaker": 0, "start": 0.0, "end": 1.0})
        if is_last and self.samples > 16000:
            ended.append({"speaker": 1, "start": 1.0, "end": self.samples / 16000})
        return ended

    def active(self):
        return [{"speaker": 1, "start": 1.0, "end": self.time()}] if self.samples > 16000 else []

    def time(self):
        return self.samples / 16000

    def close(self):
        self.closed += 1
        if self.closed == 1:
            self.owner.open_streams -= 1


class FakeDiarizer:
    def __init__(self, max_streams=2):
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.max_streams = max_streams
        self.open_streams = 0
        self.streams = []
        self.latencies = []

    def call(self, fn):
        return self.executor.submit(fn)

    def open(self, latency="low"):
        if self.open_streams >= self.max_streams:
            raise DiarizationBusy("full")
        self.open_streams += 1
        self.latencies.append(latency)
        stream = FakeStream(self)
        self.streams.append(stream)
        return stream


def pcm(seconds, value=1000):
    return (np.full(int(seconds * 16000), value, dtype="<i2")).tobytes()


class LiveDiarizationRouteTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"QWEN3_ASR_API_KEY": KEY})
        self.env.start()
        self.diarizer = FakeDiarizer()
        self.get = mock.patch.object(api_server, "_get_diarizer", lambda: self.diarizer)
        self.get.start()
        self.client = TestClient(api_server.app)

    def tearDown(self):
        self.get.stop()
        self.env.stop()

    def connect(self, query="", key=KEY):
        headers = {"X-Api-Key": key} if key else {}
        return self.client.websocket_connect(PATH + query, headers=headers)

    def closed_with(self, ws):
        with self.assertRaises(WebSocketDisconnect) as caught:
            ws.receive_json()
        return caught.exception.code

    def test_a_stream_is_diarized_and_ended(self):
        with self.connect() as ws:
            ready = ws.receive_json()
            self.assertEqual(
                {"type": "ready", "sample_rate": 16000, "latency": "low", "latency_seconds": 1.04}, ready
            )
            ws.send_bytes(pcm(0.5))
            # Nothing ended and nobody speaking yet: nothing is said.
            ws.send_bytes(pcm(0.75))
            first = ws.receive_json()
            self.assertEqual("diarization", first["type"])
            self.assertEqual([{"speaker": 0, "start": 0.0, "end": 1.0}], first["ended"])
            self.assertEqual([1], [segment["speaker"] for segment in first["active"]])
            self.assertEqual(1.25, first["time"])

            # The same speaker going on, nothing ended: nothing new is said.
            ws.send_bytes(pcm(0.25))
            ws.send_text('{"type": "end"}')
            last = ws.receive_json()
            self.assertEqual([{"speaker": 1, "start": 1.0, "end": 1.5}], last["ended"])
            self.assertEqual({"type": "done"}, ws.receive_json())
            self.assertEqual(1000, self.closed_with(ws))

        stream = self.diarizer.streams[0]
        self.assertEqual(1, stream.closed)
        self.assertEqual(0, self.diarizer.open_streams)

    def test_samples_are_never_split_across_frames(self):
        with self.connect() as ws:
            ws.receive_json()
            data = pcm(0.01, value=-16384)
            ws.send_bytes(data[:3])
            ws.send_bytes(data[3:])
            ws.send_text('{"type": "end"}')
            ws.receive_json()
        fed = np.concatenate(self.diarizer.streams[0].fed)
        self.assertEqual(160, fed.size)
        self.assertTrue(np.allclose(fed, -0.5))

    def test_a_wrong_key_is_refused(self):
        with self.connect(key="nope") as ws:
            self.assertEqual(4401, self.closed_with(ws))
        with self.connect(key=None) as ws:
            self.assertEqual(4401, self.closed_with(ws))
        self.assertEqual([], self.diarizer.streams)

    def test_an_unknown_latency_is_refused(self):
        with self.connect("?latency=fast") as ws:
            self.assertEqual(4400, self.closed_with(ws))

    def test_a_latency_can_be_chosen(self):
        with self.connect("?latency=ultra_low") as ws:
            self.assertEqual(0.32, ws.receive_json()["latency_seconds"])
        self.assertEqual(["ultra_low"], self.diarizer.latencies)

    def test_past_the_cap_a_stream_is_refused_and_a_closed_one_frees_its_place(self):
        with self.connect() as one, self.connect() as two:
            one.receive_json()
            two.receive_json()
            with self.connect() as three:
                self.assertEqual(4429, self.closed_with(three))
        # Both went away without ending: their places are free again.
        with self.connect() as again:
            self.assertEqual("ready", again.receive_json()["type"])

    def test_without_diarization_here_a_stream_is_refused(self):
        def unavailable():
            raise DiarizationUnavailable("PARAKEET_LIB and PARAKEET_DIAR_MODEL are not set")

        with mock.patch.object(api_server, "_get_diarizer", unavailable):
            with self.connect() as ws:
                self.assertEqual(4503, self.closed_with(ws))

    def test_text_that_is_not_end_is_refused(self):
        with self.connect() as ws:
            ws.receive_json()
            ws.send_text("hello")
            self.assertEqual(4400, self.closed_with(ws))
        self.assertEqual(1, self.diarizer.streams[0].closed)


LIB = os.getenv("PARAKEET_TEST_LIB")
MODEL = os.getenv("PARAKEET_TEST_DIAR_MODEL")
WAV = os.getenv("PARAKEET_TEST_TWO_SPEAKERS_WAV")


@unittest.skipUnless(LIB and MODEL and WAV, "set PARAKEET_TEST_LIB, PARAKEET_TEST_DIAR_MODEL, PARAKEET_TEST_TWO_SPEAKERS_WAV")
class ParakeetDiarizerTests(unittest.TestCase):
    """Against the real library and model: parakeet.cpp's two-speaker fixture."""

    @classmethod
    def setUpClass(cls):
        cls.diarizer = Diarizer(LIB, MODEL, max_streams=2)

    def stream_file(self, chunk_samples):
        with wave.open(WAV) as w:
            data = w.readframes(w.getnframes())
        stream = self.diarizer.call(lambda: self.diarizer.open("low")).result()
        ended = []
        try:
            for i in range(0, len(data), chunk_samples * 2):
                piece = pcm16_to_float(data[i : i + chunk_samples * 2])
                ended += self.diarizer.call(lambda p=piece: stream.feed(p)).result()
            ended += self.diarizer.call(lambda: stream.feed(np.zeros(0, np.float32), True)).result()
        finally:
            self.diarizer.call(stream.close).result()
        return ended

    def test_two_speakers_are_told_apart_live(self):
        ended = self.stream_file(1600)
        self.assertEqual([0, 1, 1, 0, 1], [segment["speaker"] for segment in ended])
        self.assertAlmostEqual(0.52, ended[0]["start"], delta=0.05)
        self.assertAlmostEqual(23.6, ended[-1]["end"], delta=0.05)

    def test_the_pieces_audio_comes_in_do_not_change_the_result(self):
        small = self.stream_file(320)
        large = self.stream_file(16000)
        self.assertEqual([s["speaker"] for s in small], [s["speaker"] for s in large])

    def test_the_cap_holds_and_a_closed_stream_frees_its_place(self):
        open_one = lambda: self.diarizer.call(lambda: self.diarizer.open("low")).result()
        one, two = open_one(), open_one()
        with self.assertRaises(DiarizationBusy):
            open_one()
        self.diarizer.call(one.close).result()
        three = open_one()
        for stream in (two, three):
            self.diarizer.call(stream.close).result()

    def test_closing_frees_every_stream_and_ends_diarizing(self):
        diarizer = Diarizer(LIB, MODEL, max_streams=2)
        diarizer.call(lambda: diarizer.open("low")).result()
        diarizer.close()
        diarizer.close()
        with self.assertRaises((DiarizationUnavailable, RuntimeError)):
            diarizer.call(lambda: diarizer.open("low")).result()

    def test_a_file_that_is_not_a_diarization_model_is_refused(self):
        bad = Path(WAV)
        with self.assertRaises(DiarizationUnavailable):
            Diarizer(LIB, str(bad))


if __name__ == "__main__":
    unittest.main()

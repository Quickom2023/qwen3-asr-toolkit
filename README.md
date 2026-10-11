# Qwen3-ASR-Toolkit

- `source asr-env/bin/acticate`

- `pip install vllm`

- `vllm serve Qwen/Qwen3-ASR-1.7B --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.4 --max-model-len 4096 --max-num-seqs 24 --max-num-batched-tokens 2048 --no-enforce-eager`

- `pip install -e .`

- `QWEN3_ASR_API_URL="http://127.0.0.1:8000/v1/audio/transcriptions" QWEN3_ASR_HOST="0.0.0.0" QWEN3_ASR_PORT="8001" QWEN3_ASR_AUTO_CLEAN_CACHE="true" qwen3-asr-api`

## Voiceprint rooms

Add a user to a room (room membership is stored in the voiceprint SQLite database; repeating the request is safe):

```sh
curl -X POST "http://localhost:8001/voiceprints/rooms/team-a/users" \
  -H "X-Api-Key: $VOICEPRINT_API_KEY" \\
  -F "user_id=u_1"
```

Search only the enrolled members of that room:

```sh
curl -X POST "http://localhost:8001/voiceprints/search" \
  -H "X-Api-Key: $VOICEPRINT_API_KEY" \\
  -F "room_id=team-a" -F "file=@sample.wav"
```

`/voiceprints/search` still accepts repeated `user_ids` form fields for existing clients. Send either `room_id` or `user_ids`.

## Live speaker diarization

`/voiceprints/diarize/stream` is a WebSocket that diarizes one microphone live
with [parakeet.cpp](https://github.com/mudler/parakeet.cpp) and NVIDIA
Nemotron-3-Diarization: who is speaking, as speaker numbers that stay the same
for the whole stream. Send the `X-Api-Key` header, then the microphone's audio
as binary frames of 16 kHz mono s16le PCM, then `{"type": "end"}`:

```
wss://s2t.example/voiceprints/diarize/stream?latency=low     # low (1.04 s), very_low, ultra_low, model
<- {"type": "ready", "sample_rate": 16000, "latency": "low", "latency_seconds": 1.04}
<- {"type": "diarization", "time": 12.3, "ended": [{"speaker": 0, "start": 4.1, "end": 9.8}],
    "active": [{"speaker": 1, "start": 10.2, "end": 12.3}]}
<- {"type": "done"}
```

Closes with 4401 (wrong key), 4400 (bad request), 4503 (not configured here)
or 4429 (as many streams open as allowed): go on without diarization.

The model is loaded once, on the first stream, and shared by all of them; one
thread does every call into the library. Configure:

| Variable | Meaning |
|---|---|
| `PARAKEET_LIB` | path to `libparakeet.so` (built with `-DPARAKEET_SHARED=ON`, and `-DPARAKEET_GGML_CUDA=ON` for the GPU) |
| `PARAKEET_DIAR_MODEL` | path to `nemotron-3-diarization-f16.gguf` |
| `PARAKEET_DIAR_MAX_STREAMS` | streams open at once, default 8 |

Tests against the real library: set `PARAKEET_TEST_LIB`, `PARAKEET_TEST_DIAR_MODEL`
and `PARAKEET_TEST_TWO_SPEAKERS_WAV` (parakeet.cpp's `tests/fixtures/two_speakers.wav`).

## Deploying to the ASR server

Deploy the latest `prod` commit to `s2t.quickom.net` and restart the API service:

```sh
DEPLOY_SSH_AUTH_SOCK="$SSH_AUTH_SOCK" ./deploy.sh
```

The script preserves untracked server data, stops if tracked server files have local edits, and leaves the vLLM process running.

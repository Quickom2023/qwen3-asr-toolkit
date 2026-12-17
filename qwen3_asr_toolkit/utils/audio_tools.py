import os
import librosa
import subprocess
import tempfile
import numpy as np
import soundfile as sf
import traceback
from typing import Optional

from silero_vad import get_speech_timestamps


WAV_SAMPLE_RATE = 16000


def _debug_enabled() -> bool:
    return os.getenv("QWEN3_ASR_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


def _debug_log(message: str) -> None:
    if _debug_enabled():
        print(f"[qwen3-asr-debug][pid={os.getpid()}] {message}", flush=True)


def _validate_decoded_audio(wav_data: np.ndarray) -> None:
    if wav_data is None or len(wav_data) == 0:
        raise ValueError("decoded audio is empty.")
    if not np.isfinite(np.sum(wav_data, dtype=np.float64)):
        raise ValueError("decoded audio contains NaN/Inf values.")


def _probe_channels(file_path: str) -> int:
    process = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=channels", "-of", "csv=p=0", file_path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr.decode("utf-8", errors="ignore").strip() or "ffprobe failed")
    try:
        return max(1, int(process.stdout.decode().strip().split(",")[0]))
    except ValueError:
        raise RuntimeError("no audio stream found")


def _load_with_ffmpeg(file_path: str, max_seconds: Optional[float] = None) -> np.ndarray:
    # ffmpeg streams the decode, so memory stays at the size of the 16 kHz mono
    # result; librosa holds the whole file at its native rate and channel count first.
    # The pan filter averages the channels like librosa: plain `-ac 1` is ~3 dB louder.
    channels = _probe_channels(file_path)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", file_path, "-vn"]
    if channels > 1:
        gain = 1.0 / channels
        mix = "+".join(f"{gain}*c{i}" for i in range(channels))
        command += ["-af", f"pan=mono|c0={mix}"]
    command += ["-ar", str(WAV_SAMPLE_RATE), "-ac", "1"]
    if max_seconds is not None:
        command += ["-t", str(max_seconds)]

    fd, raw_path = tempfile.mkstemp(suffix=".f32")
    os.close(fd)
    try:
        process = subprocess.run(
            command + ["-f", "f32le", raw_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if process.returncode != 0:
            raise RuntimeError(process.stderr.decode("utf-8", errors="ignore").strip() or "ffmpeg failed")
        wav_data = np.fromfile(raw_path, dtype=np.float32)
    finally:
        try:
            os.remove(raw_path)
        except OSError:
            pass
    _validate_decoded_audio(wav_data)
    return wav_data


def load_audio(file_path: str, max_seconds: Optional[float] = None) -> np.ndarray:
    """Decodes to 16 kHz mono float32; with max_seconds, stops decoding after that much audio."""
    try:
        _debug_log("Using ffmpeg to load audio")
        return _load_with_ffmpeg(file_path, max_seconds)
    except Exception as ffmpeg_e:
        _debug_log(f"ffmpeg decode rejected: {ffmpeg_e}")
        try:
            wav_data, _ = librosa.load(file_path, sr=WAV_SAMPLE_RATE, mono=True, duration=max_seconds)
            _validate_decoded_audio(wav_data)
            return wav_data
        except Exception as librosa_e:
            raise RuntimeError(
                f"Failed to load audio from '{file_path}'. "
                f"ffmpeg_error={ffmpeg_e}; librosa_error={librosa_e}"
            )


def has_speech(wav: np.ndarray, worker_vad_model, threshold: float = 0.2) -> bool:
    speech_timestamps = get_speech_timestamps(
        wav,
        worker_vad_model,
        threshold=threshold,
        sampling_rate=WAV_SAMPLE_RATE,
        return_seconds=False,
        min_speech_duration_ms=10,
        min_silence_duration_ms=500,
    )
    # print(f"has_speech timestamps count={len(speech_timestamps) if speech_timestamps else 0}")
    # if speech_timestamps:
    #     print(f"has_speech timestamps preview={speech_timestamps[:5]}")
    return bool(speech_timestamps)


def process_vad(wav: np.ndarray, worker_vad_model, segment_threshold_s: int = 120, max_segment_threshold_s: int = 180) -> list[np.ndarray]:
    try:
        _debug_log(
            f"process_vad start: wav_len={len(wav)}, segment_threshold_s={segment_threshold_s}, "
            f"max_segment_threshold_s={max_segment_threshold_s}"
        )
        vad_params = {
            'sampling_rate': WAV_SAMPLE_RATE,
            'return_seconds': False,
            'min_speech_duration_ms': 1500,
            'min_silence_duration_ms': 500
        }

        speech_timestamps = get_speech_timestamps(
            wav,
            worker_vad_model,
            **vad_params
        )
        _debug_log(f"speech_timestamps count={len(speech_timestamps) if speech_timestamps else 0}")
        if speech_timestamps:
            preview = speech_timestamps[:5]
            _debug_log(f"speech_timestamps preview={preview}")

        if not speech_timestamps:
            raise ValueError("No speech segments detected by VAD.")

        potential_split_points_s = {0.0, len(wav)}
        for i in range(len(speech_timestamps)):
            start_of_next_s = speech_timestamps[i]['start']
            if start_of_next_s is None:
                _debug_log(f"speech_timestamps[{i}]['start'] is None; full_item={speech_timestamps[i]}")
            potential_split_points_s.add(start_of_next_s)
        sorted_potential_splits = sorted(list(potential_split_points_s))

        final_split_points_s = {0.0, len(wav)}
        segment_threshold_samples = segment_threshold_s * WAV_SAMPLE_RATE
        target_time = segment_threshold_samples
        while target_time < len(wav):
            closest_point = min(sorted_potential_splits, key=lambda p: abs(p - target_time))
            final_split_points_s.add(closest_point)
            target_time += segment_threshold_samples
        final_ordered_splits = sorted(list(final_split_points_s))

        max_segment_threshold_samples = max_segment_threshold_s * WAV_SAMPLE_RATE
        new_split_points = [0.0]

        # Make sure that each audio segment does not exceed max_segment_threshold_s
        for i in range(1, len(final_ordered_splits)):
            start = final_ordered_splits[i - 1]
            end = final_ordered_splits[i]
            segment_length = end - start

            if segment_length <= max_segment_threshold_samples:
                new_split_points.append(end)
            else:
                num_subsegments = int(np.ceil(segment_length / max_segment_threshold_samples))
                subsegment_length = segment_length / num_subsegments

                for j in range(1, num_subsegments):
                    split_point = start + j * subsegment_length
                    new_split_points.append(split_point)

                new_split_points.append(end)

        segmented_wavs = []
        for i in range(len(new_split_points) - 1):
            start_sample = int(new_split_points[i])
            end_sample = int(new_split_points[i + 1])
            segmented_wavs.append((start_sample, end_sample, wav[start_sample:end_sample]))
        return segmented_wavs

    except Exception as e:
        _debug_log(f"process_vad exception: {e.__class__.__name__}: {e}")
        _debug_log(traceback.format_exc())
        segmented_wavs = []
        total_samples = len(wav)
        max_chunk_size_samples = max_segment_threshold_s * WAV_SAMPLE_RATE
        _debug_log(
            f"fallback chunking: total_samples={total_samples}, max_chunk_size_samples={max_chunk_size_samples}"
        )

        for start_sample in range(0, total_samples, max_chunk_size_samples):
            end_sample = min(start_sample + max_chunk_size_samples, total_samples)
            segment = wav[start_sample:end_sample]
            if len(segment) > 0:
                segmented_wavs.append((start_sample, end_sample, segment))
        _debug_log(f"fallback chunking produced segments={len(segmented_wavs)}")

        return segmented_wavs


def save_audio_file(wav: np.ndarray, file_path: str):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    sf.write(file_path, wav, WAV_SAMPLE_RATE)

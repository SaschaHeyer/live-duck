"""Lightweight pure-NumPy speaker enrollment and real-time voice identification.

Designed to run in a few milliseconds on both macOS and Raspberry Pi Zero 2 W
without PyTorch or heavy ML runtimes. Uses energy-based VAD + MFCC + delta-MFCC
statistics (mean & std) to form L2-normalized voiceprint vectors matched via
cosine similarity.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from live_duck.audio import CHANNELS, INPUT_SAMPLE_RATE
from live_duck.memory import DEFAULT_DATA_DIR

log = logging.getLogger(__name__)

DEFAULT_SPEAKERS_PATH = DEFAULT_DATA_DIR / "speakers.json"


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(n_fft: int, sample_rate: int, n_mels: int = 26) -> np.ndarray:
    low_mel = _hz_to_mel(80.0)
    high_mel = _hz_to_mel(min(sample_rate / 2.0, 7600.0))
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fbank[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fbank[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fbank


def _dct_matrix(n_ceps: int, n_mels: int) -> np.ndarray:
    n = np.arange(n_mels, dtype=np.float32)
    k = np.arange(n_ceps, dtype=np.float32)[:, None]
    return np.cos(np.pi * k * (n + 0.5) / n_mels).astype(np.float32) * np.sqrt(2.0 / n_mels)


_FBANK_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_DCT_CACHE: dict[tuple[int, int], np.ndarray] = {}


def extract_voiceprint(
    pcm_16k: bytes,
    sample_rate: int = INPUT_SAMPLE_RATE,
    min_voiced_frames: int = 18,
    energy_threshold: float = 0.006,
) -> np.ndarray | None:
    """Extract an L2-normalized speaker voiceprint from 16-bit mono PCM audio.

    Returns None if the clip does not contain enough voiced speech.
    """
    if not pcm_16k:
        return None
    samples = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size < int(sample_rate * 0.4):
        return None

    frame_len = int(0.025 * sample_rate)  # 400 samples @ 16kHz
    frame_step = int(0.010 * sample_rate)  # 160 samples @ 16kHz
    n_fft = 512
    n_mels = 26
    n_ceps = 20

    num_frames = 1 + (len(samples) - frame_len) // frame_step
    if num_frames < min_voiced_frames:
        return None

    # Energy VAD on raw signal (before pre-emphasis attenuates vocal fundamentals)
    indices = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * frame_step
    raw_frames = samples[indices]
    rms = np.sqrt(np.mean(raw_frames * raw_frames, axis=1) + 1e-10)
    voiced_mask = rms > energy_threshold
    if int(np.sum(voiced_mask)) < min_voiced_frames:
        return None

    # Pre-emphasis for MFCC extraction
    emphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])
    frames = emphasized[indices][voiced_mask]

    # Window + FFT power spectrum
    window = np.hanning(frame_len).astype(np.float32)
    frames = frames * window[None, :]
    mag = np.abs(np.fft.rfft(frames, n=n_fft))
    power = (mag * mag) / n_fft

    fb_key = (n_fft, sample_rate, n_mels)
    if fb_key not in _FBANK_CACHE:
        _FBANK_CACHE[fb_key] = _mel_filterbank(n_fft, sample_rate, n_mels)
    fbank = _FBANK_CACHE[fb_key]

    mel_energies = np.dot(power, fbank.T)
    mel_energies = np.log(np.maximum(mel_energies, 1e-10))

    dct_key = (n_ceps, n_mels)
    if dct_key not in _DCT_CACHE:
        _DCT_CACHE[dct_key] = _dct_matrix(n_ceps, n_mels)
    mfcc = np.dot(mel_energies, _DCT_CACHE[dct_key].T)

    # Drop C0 (overall loudness) so volume changes don't skew speaker identity
    mfcc = mfcc[:, 1:]

    # First-order deltas
    deltas = np.diff(mfcc, axis=0, prepend=mfcc[:1])

    feat = np.concatenate(
        [
            np.mean(mfcc, axis=0),
            np.std(mfcc, axis=0),
            np.mean(deltas, axis=0),
            np.std(deltas, axis=0),
        ]
    ).astype(np.float32)

    norm = float(np.linalg.norm(feat))
    if norm < 1e-8:
        return None
    return feat / norm


class SpeakerStore:
    """Persistent store of enrolled speaker voiceprints."""

    def __init__(self, path: Path | str = DEFAULT_SPEAKERS_PATH) -> None:
        self.path = Path(path)
        self._speakers: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._speakers = raw
        except (OSError, json.JSONDecodeError):
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._speakers, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def names(self) -> list[str]:
        return sorted(self._speakers.keys())

    def enroll(self, name: str, pcm_16k: bytes, sample_rate: int = INPUT_SAMPLE_RATE) -> bool:
        vec = extract_voiceprint(pcm_16k, sample_rate=sample_rate)
        if vec is None:
            return False

        clean_name = name.strip()
        if clean_name in self._speakers:
            prev = np.asarray(self._speakers[clean_name]["embedding"], dtype=np.float32)
            n = int(self._speakers[clean_name].get("samples", 1))
            merged = (prev * n + vec) / (n + 1)
            merged = merged / max(float(np.linalg.norm(merged)), 1e-8)
            self._speakers[clean_name] = {
                "embedding": merged.tolist(),
                "samples": n + 1,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        else:
            self._speakers[clean_name] = {
                "embedding": vec.tolist(),
                "samples": 1,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        self.save()
        return True

    def remove(self, name: str) -> bool:
        for existing in list(self._speakers):
            if existing.lower() == name.strip().lower():
                del self._speakers[existing]
                self.save()
                return True
        return False

    def identify(
        self,
        pcm_16k: bytes,
        threshold: float = 0.72,
        margin: float = 0.03,
    ) -> tuple[str | None, float]:
        """Return (speaker_name, cosine_score) or (None, best_score) if below threshold."""
        if not self._speakers:
            return None, 0.0
        vec = extract_voiceprint(pcm_16k)
        if vec is None:
            return None, 0.0

        scores: list[tuple[str, float]] = []
        for name, info in self._speakers.items():
            emb = np.asarray(info["embedding"], dtype=np.float32)
            if emb.shape == vec.shape:
                scores.append((name, float(np.dot(vec, emb))))

        if not scores:
            return None, 0.0

        scores.sort(key=lambda x: x[1], reverse=True)
        best_name, best_score = scores[0]
        if best_score < threshold:
            return None, best_score
        if len(scores) > 1 and (best_score - scores[1][1]) < margin:
            return None, best_score
        return best_name, best_score



    def list_profiles(self) -> list[dict]:
        """Return metadata for all enrolled speakers."""
        return [
            {
                "name": name,
                "samples": int(data.get("samples", 1)),
                "updated_at": data.get("updated_at", ""),
            }
            for name, data in sorted(self._speakers.items())
        ]

    def score_all(
        self,
        pcm_16k: bytes,
        threshold: float = 0.72,
        margin: float = 0.03,
    ) -> dict:
        """Score audio against every enrolled speaker for live UI diagnostics."""
        if not self._speakers:
            return {"matched": None, "score": 0.0, "scores": [], "speech_detected": False}
        vec = extract_voiceprint(pcm_16k)
        if vec is None:
            return {
                "matched": None,
                "score": 0.0,
                "scores": [{"name": n, "score": 0.0} for n in sorted(self._speakers)],
                "speech_detected": False,
            }
        ranked: list[tuple[str, float]] = []
        for name, data in self._speakers.items():
            ref = np.asarray(data["embedding"], dtype=np.float32)
            score = float(np.dot(vec, ref))
            ranked.append((name, max(0.0, min(1.0, score))))
        ranked.sort(key=lambda item: item[1], reverse=True)
        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        matched = (
            best_name
            if best_score >= threshold and (len(ranked) == 1 or (best_score - second_score) >= margin)
            else None
        )
        return {
            "matched": matched,
            "score": round(best_score, 4),
            "scores": [{"name": n, "score": round(s, 4)} for n, s in ranked],
            "speech_detected": True,
        }


class SpeakerStreamTracker:
    """Tracks who is currently speaking from live 16 kHz PCM mic chunks.

    Segments turns on short pauses (`silence_flush_sec`) or playback gaps so a
    previous speaker's trailing audio never bleeds into the next person's short
    utterance, and logs per-speaker scores for diagnostics.
    """

    def __init__(
        self,
        store: SpeakerStore,
        window_sec: float = 1.0,
        threshold: float = 0.72,
        cooldown_sec: float = 0.8,
        silence_flush_sec: float = 0.35,
        min_utterance_sec: float = 0.55,
        vad_threshold: float = 0.012,
    ) -> None:
        self.store = store
        self.window_bytes = int(INPUT_SAMPLE_RATE * 2 * window_sec)
        self.min_utterance_bytes = int(INPUT_SAMPLE_RATE * 2 * min_utterance_sec)
        self.threshold = threshold
        self.cooldown_sec = cooldown_sec
        self.silence_flush_sec = silence_flush_sec
        self.vad_threshold = vad_threshold
        self._buf = bytearray()
        self._silence_sec = 0.0
        self._last_chunk_mono = 0.0
        self._last_check = 0.0
        self.current_speaker: str | None = None
        self.last_result: dict[str, Any] | None = None

    def reset_buffer(self) -> None:
        """Drop buffered audio (e.g. after duck finishes speaking)."""
        self._buf.clear()
        self._silence_sec = 0.0

    def _evaluate_buffer(self, now: float) -> tuple[str, float] | None:
        clip = bytes(self._buf[-self.window_bytes :])
        self._buf.clear()
        self._silence_sec = 0.0
        self._last_check = now

        res = self.store.score_all(clip, threshold=self.threshold)
        self.last_result = res
        if res.get("speech_detected"):
            summary = ", ".join(
                f"{item['name']}={item['score']:.2f}" for item in res.get("scores", [])
            )
            matched = res.get("matched")
            log.info(
                "Voice ID: %s -> %s (current=%s)",
                summary,
                matched or "no-match",
                self.current_speaker or "none",
            )
            if matched and matched != self.current_speaker:
                self.current_speaker = matched
                return matched, float(res["score"])
        return None

    def feed(self, pcm_16k: bytes) -> tuple[str, float] | None:
        """Feed a live mic chunk. Returns (speaker_name, score) whenever speaker changes."""
        if not self.store.names or not pcm_16k:
            return None

        now = time.monotonic()
        # A gap > 0.5s between chunks (e.g. half-duplex mute while duck spoke) starts a fresh turn
        if self._last_chunk_mono > 0.0 and (now - self._last_chunk_mono) > 0.5:
            self._buf.clear()
            self._silence_sec = 0.0
        self._last_chunk_mono = now

        samples = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32) / 32768.0
        chunk_dur = samples.size / INPUT_SAMPLE_RATE
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0

        # Large one-shot clips (e.g. unit tests or batch calls >= window_sec) evaluate directly
        if len(pcm_16k) >= self.window_bytes:
            self._buf.extend(pcm_16k)
            if (now - self._last_check) >= self.cooldown_sec:
                return self._evaluate_buffer(now)
            return None

        if rms >= self.vad_threshold:
            self._silence_sec = 0.0
            self._buf.extend(pcm_16k)
            if len(self._buf) > self.window_bytes * 2:
                del self._buf[: len(self._buf) - self.window_bytes]
            if len(self._buf) >= self.window_bytes and (now - self._last_check) >= self.cooldown_sec:
                return self._evaluate_buffer(now)
            return None

        # Silence chunk: accumulate pause duration and flush/score completed short utterance
        if self._buf:
            self._silence_sec += chunk_dur
            if self._silence_sec >= self.silence_flush_sec:
                if len(self._buf) >= self.min_utterance_bytes and (now - self._last_check) >= self.cooldown_sec:
                    return self._evaluate_buffer(now)
                self._buf.clear()
                self._silence_sec = 0.0
        return None


def record_enrollment_audio(
    duration_sec: float = 6.0,
    input_device: int | str | None = None,
) -> bytes:
    """Record 16 kHz mono 16-bit PCM audio from the microphone for enrollment."""
    try:
        import sounddevice as sd

        frames = int(duration_sec * INPUT_SAMPLE_RATE)
        recording = sd.rec(
            frames,
            samplerate=INPUT_SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            device=input_device,
        )
        sd.wait()
        return recording.tobytes()
    except (ImportError, OSError):
        import math
        import subprocess

        cmd = [
            "arecord",
            "-q",
            "-t", "raw",
            "-f", "S16_LE",
            "-r", str(INPUT_SAMPLE_RATE),
            "-c", str(CHANNELS),
            "-d", str(max(1, math.ceil(duration_sec))),
        ]
        if input_device is not None:
            cmd.extend(["-D", str(input_device)])
        res = subprocess.run(cmd, capture_output=True, check=True)
        return res.stdout

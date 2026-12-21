"""Low-latency PCM audio capture (16 kHz) and playback (24 kHz).

Uses `sounddevice` (PortAudio) when available, and automatically falls back to
ALSA CLI tools (`arecord` / `aplay`) on minimal Linux targets like Microduck OS
where `libportaudio` is not installed.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import queue
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None  # type: ignore[assignment]

INPUT_SAMPLE_RATE = 16_000   # Gemini Live expects 16 kHz, 16-bit mono PCM
OUTPUT_SAMPLE_RATE = 24_000  # Gemini Live outputs 24 kHz, 16-bit mono PCM
CHANNELS = 1
CHUNK_MS = 40                # 40 ms frames = 640 samples @ 16 kHz
INPUT_BLOCKSIZE = int(INPUT_SAMPLE_RATE * CHUNK_MS / 1000)


def _has_alsa_cli() -> bool:
    return bool(shutil.which("arecord") and shutil.which("aplay"))


def synthesize_chime(notes_hz: list[float], note_sec: float = 0.13, volume: float = 0.90) -> bytes:
    """Synthesize a clean multi-note sine chime as 24 kHz 16-bit mono PCM.

    Includes a 120 ms silent lead-in so Microduck's speaker amp wakes up before
    the first note plays.
    """
    parts: list[np.ndarray] = [np.zeros(int(OUTPUT_SAMPLE_RATE * 0.12), dtype=np.float32)]
    n_samples = int(OUTPUT_SAMPLE_RATE * note_sec)
    fade = min(int(OUTPUT_SAMPLE_RATE * 0.014), n_samples // 4)
    env = np.ones(n_samples, dtype=np.float32)
    if fade > 0:
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    t = np.arange(n_samples, dtype=np.float32) / OUTPUT_SAMPLE_RATE
    gap = np.zeros(int(OUTPUT_SAMPLE_RATE * 0.045), dtype=np.float32)

    for idx, freq in enumerate(notes_hz):
        tone = np.sin(2.0 * np.pi * freq * t) * env * volume
        parts.append(tone)
        if idx < len(notes_hz) - 1:
            parts.append(gap)

    wave = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    pcm = np.clip(wave * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def play_chime(
    notes_hz: list[float],
    note_sec: float = 0.11,
    output_device: int | str | None = None,
) -> None:
    """Play a brief feedback chime via ALSA `aplay` (no-op if unavailable)."""
    if not shutil.which("aplay"):
        return
    pcm = synthesize_chime(notes_hz, note_sec=note_sec)
    cmd = [
        "aplay",
        "-q",
        "-t", "raw",
        "-f", "S16_LE",
        "-r", str(OUTPUT_SAMPLE_RATE),
        "-c", "1",
    ]
    if output_device is not None:
        cmd.extend(["-D", str(output_device)])
    try:
        subprocess.run(
            cmd,
            input=pcm,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
    except Exception:
        log.debug("Chime playback failed", exc_info=True)


def play_duck_sound(
    category: str,
    sounds_dir: str | Path = "/var/lib/robot/sounds",
    output_device: int | str | None = None,
) -> bool:
    """Play a native Microduck voice WAV from `/var/lib/robot/sounds/<category>/`."""
    if not shutil.which("aplay"):
        return False
    folder = Path(sounds_dir) / category
    if not folder.is_dir():
        return False
    wavs = sorted(folder.glob("*.wav"))
    if not wavs:
        return False
    choice = random.choice(wavs)
    cmd = ["aplay", "-q"]
    if output_device is not None:
        cmd.extend(["-D", str(output_device)])
    cmd.append(str(choice))
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        log.debug("Duck sound playback failed", exc_info=True)
        return False


def list_audio_devices() -> str:
    """Return a formatted list of available audio input/output devices."""
    if sd is not None:
        return str(sd.query_devices())
    if _has_alsa_cli():
        parts: list[str] = []
        for label, cmd in (("ALSA Capture (arecord -l)", ["arecord", "-l"]), ("ALSA Playback (aplay -l)", ["aplay", "-l"])):
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            out = (res.stdout or res.stderr).strip()
            parts.append(f"=== {label} ===\n{out}")
        return "\n\n".join(parts)
    return "No audio backend available (install PortAudio for sounddevice, or ALSA arecord/aplay)."


class AudioIO:
    """Bidirectional audio streams with optional half-duplex echo gating.

    On a small robot like Microduck where the speaker and microphones are
    centimeters apart, `half_duplex=True` mutes microphone transmission while
    the robot is speaking (+ a short tail) to prevent self-triggering.
    Disable it (`--no-half-duplex`) when using headphones or hardware/PipeWire AEC.
    """

    def __init__(
        self,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        half_duplex: bool = True,
        echo_tail_sec: float = 0.25,
    ) -> None:
        self.input_device = input_device
        self.output_device = output_device
        self.half_duplex = half_duplex
        self.echo_tail_sec = echo_tail_sec

        self.mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
        self._play_buffer = bytearray()
        self._speaking_until: float = 0.0
        self._playback_end_mono: float = 0.0
        self._mouth_frames: collections.deque[tuple[float, float]] = collections.deque()
        self._mouth_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._in_stream: Any = None
        self._out_stream: Any = None

        # ALSA fallback state
        self._use_alsa = sd is None
        self._stop_event = threading.Event()
        self._alsa_play_queue: queue.Queue[bytes | None] = queue.Queue()
        self._arecord_proc: subprocess.Popen[bytes] | None = None
        self._aplay_proc: subprocess.Popen[bytes] | None = None
        self._aplay_lock = threading.Lock()
        self._capture_thread: threading.Thread | None = None
        self._playback_thread: threading.Thread | None = None

    @property
    def is_speaking(self) -> bool:
        return bool(self._play_buffer) or (time.monotonic() < self._speaking_until)

    def _record_mouth_envelope(self, pcm_24k: bytes, start_mono: float) -> None:
        """Precompute 50 ms beak-open levels (0.0..0.95) for real-time lip-sync."""
        samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return
        step = int(OUTPUT_SAMPLE_RATE * 0.05)  # 50 ms = 1200 samples
        frames: list[tuple[float, float]] = []
        t = start_mono
        for i in range(0, samples.size, step):
            seg = samples[i : i + step]
            rms = float(np.sqrt(np.mean(seg * seg)))
            # Smooth speech loudness curve: noise floor ~0.015, full open ~0.22
            level = max(0.0, min(0.95, (rms - 0.015) / 0.20))
            frames.append((t, level))
            t += seg.size / OUTPUT_SAMPLE_RATE
        with self._mouth_lock:
            self._mouth_frames.extend(frames)
            # Keep bounded if playback stalls
            while len(self._mouth_frames) > 600:
                self._mouth_frames.popleft()

    def current_mouth_level(self) -> float:
        """Return target beak openness (0.0..0.95) for the current playback moment."""
        now = time.monotonic()
        with self._mouth_lock:
            if not self._mouth_frames:
                return 0.0
            # Drop stale frames older than 80 ms before `now`
            level = 0.0
            while self._mouth_frames and self._mouth_frames[0][0] <= now:
                _, level = self._mouth_frames.popleft()
            if now > self._playback_end_mono + 0.08:
                self._mouth_frames.clear()
                return 0.0
            return level

    def enqueue_playback(self, pcm_24k: bytes) -> None:
        """Append 24 kHz 16-bit mono PCM bytes to the speaker buffer."""
        if not pcm_24k:
            return
        now = time.monotonic()
        chunk_sec = len(pcm_24k) / (OUTPUT_SAMPLE_RATE * 2)
        if self._use_alsa:
            start_mono = max(now, self._playback_end_mono)
            self._playback_end_mono = start_mono + chunk_sec
            self._speaking_until = self._playback_end_mono + self.echo_tail_sec
            self._record_mouth_envelope(pcm_24k, start_mono)
            self._alsa_play_queue.put(pcm_24k)
            return

        buffered_before = len(self._play_buffer) / (OUTPUT_SAMPLE_RATE * 2)
        start_mono = now + buffered_before
        self._play_buffer.extend(pcm_24k)
        # Keep speaking gate active for the buffered duration + tail
        buffered_sec = len(self._play_buffer) / (OUTPUT_SAMPLE_RATE * 2)
        self._playback_end_mono = now + buffered_sec
        self._speaking_until = self._playback_end_mono + self.echo_tail_sec
        self._record_mouth_envelope(pcm_24k, start_mono)

    def clear_playback(self) -> None:
        """Immediately flush queued audio (e.g. on user barge-in/interruption)."""
        self._play_buffer.clear()
        self._speaking_until = 0.0
        self._playback_end_mono = 0.0
        with self._mouth_lock:
            self._mouth_frames.clear()
        if self._use_alsa:
            while True:
                try:
                    self._alsa_play_queue.get_nowait()
                except queue.Empty:
                    break
            with self._aplay_lock:
                if self._aplay_proc is not None and self._aplay_proc.poll() is None:
                    try:
                        self._aplay_proc.terminate()
                    except Exception:
                        pass

    def _on_mic(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if status:
            log.debug("Mic stream status: %s", status)
        if self.half_duplex and self.is_speaking:
            return
        if self._loop is None:
            return
        data = bytes(indata)
        self._loop.call_soon_threadsafe(self._push_mic_nonblocking, data)

    def _push_mic_nonblocking(self, data: bytes) -> None:
        if self.mic_queue.full():
            try:
                self.mic_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.mic_queue.put_nowait(data)
        except asyncio.QueueFull:
            pass

    def _on_speaker(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        if status:
            log.debug("Speaker stream status: %s", status)
        needed = frames * 2  # 16-bit mono = 2 bytes/frame
        buf_len = len(self._play_buffer)
        if buf_len >= needed:
            outdata[:] = self._play_buffer[:needed]
            del self._play_buffer[:needed]
        elif buf_len > 0:
            outdata[:buf_len] = self._play_buffer
            outdata[buf_len:] = b"\x00" * (needed - buf_len)
            self._play_buffer.clear()
            self._speaking_until = time.monotonic() + self.echo_tail_sec
        else:
            outdata[:] = b"\x00" * needed

    def _alsa_capture_loop(self) -> None:
        cmd = [
            "arecord",
            "-q",
            "-t", "raw",
            "-f", "S16_LE",
            "-r", str(INPUT_SAMPLE_RATE),
            "-c", str(CHANNELS),
        ]
        if self.input_device is not None:
            cmd.extend(["-D", str(self.input_device)])

        chunk_bytes = INPUT_BLOCKSIZE * 2  # 16-bit mono
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._arecord_proc = proc
            assert proc.stdout is not None
            # Discard the first ~0.25s (6 x 40ms chunks) to skip the PDM mic startup DC pop
            warmup_chunks = 6
            while not self._stop_event.is_set():
                data = proc.stdout.read(chunk_bytes)
                if not data:
                    break
                if warmup_chunks > 0:
                    warmup_chunks -= 1
                    continue
                if self.half_duplex and self.is_speaking:
                    continue
                # Microduck's PDM face-mic runs ~-69 dBFS idle and ~-47 dBFS at conversational
                # distance; apply DC removal + 16x gain with smooth tanh soft-limiting.
                x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                x = x - float(np.mean(x))
                y = np.tanh(16.0 * x)
                boosted = np.clip(y * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                if self._loop is not None:
                    self._loop.call_soon_threadsafe(self._push_mic_nonblocking, boosted)
        except Exception:
            log.exception("ALSA capture loop failed")
        finally:
            if self._arecord_proc is not None and self._arecord_proc.poll() is None:
                try:
                    self._arecord_proc.terminate()
                except Exception:
                    pass

    def _close_aplay(self, proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _alsa_playback_loop(self) -> None:
        cmd = [
            "aplay",
            "-q",
            "-t", "raw",
            "-f", "S16_LE",
            "-r", str(OUTPUT_SAMPLE_RATE),
            "-c", str(CHANNELS),
        ]
        if self.output_device is not None:
            cmd.extend(["-D", str(self.output_device)])

        proc: subprocess.Popen[bytes] | None = None
        try:
            while not self._stop_event.is_set():
                try:
                    chunk = self._alsa_play_queue.get(timeout=0.35)
                except queue.Empty:
                    if proc is not None:
                        with self._aplay_lock:
                            self._aplay_proc = None
                        self._close_aplay(proc)
                        proc = None
                    continue

                if chunk is None:
                    break

                # Write chunk with retry in case `robotctl quack` briefly holds ALSA speaker
                for attempt in range(8):
                    if proc is None or proc.poll() is not None:
                        if proc is not None:
                            err = b""
                            try:
                                if proc.stderr is not None:
                                    err = proc.stderr.read() or b""
                            except Exception:
                                pass
                            if err:
                                log.debug("aplay exited: %s", err.decode(errors="replace").strip())
                            self._close_aplay(proc)
                        proc = subprocess.Popen(
                            cmd,
                            stdin=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )
                        with self._aplay_lock:
                            self._aplay_proc = proc

                    try:
                        assert proc.stdin is not None
                        proc.stdin.write(chunk)
                        proc.stdin.flush()
                        break
                    except BrokenPipeError:
                        with self._aplay_lock:
                            self._aplay_proc = None
                        self._close_aplay(proc)
                        proc = None
                        if attempt < 7 and not self._stop_event.is_set():
                            time.sleep(0.12)
        except Exception:
            log.exception("ALSA playback loop failed")
        finally:
            with self._aplay_lock:
                self._aplay_proc = None
            self._close_aplay(proc)

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if not self._use_alsa and sd is not None:
            self._in_stream = sd.RawInputStream(
                samplerate=INPUT_SAMPLE_RATE,
                blocksize=INPUT_BLOCKSIZE,
                device=self.input_device,
                channels=CHANNELS,
                dtype="int16",
                callback=self._on_mic,
            )
            self._out_stream = sd.RawOutputStream(
                samplerate=OUTPUT_SAMPLE_RATE,
                blocksize=int(OUTPUT_SAMPLE_RATE * CHUNK_MS / 1000),
                device=self.output_device,
                channels=CHANNELS,
                dtype="int16",
                callback=self._on_speaker,
            )
            self._in_stream.start()
            self._out_stream.start()
            backend = "sounddevice"
        elif _has_alsa_cli():
            self._use_alsa = True
            self._stop_event.clear()
            self._capture_thread = threading.Thread(
                target=self._alsa_capture_loop, name="alsa-capture", daemon=True
            )
            self._playback_thread = threading.Thread(
                target=self._alsa_playback_loop, name="alsa-playback", daemon=True
            )
            self._capture_thread.start()
            self._playback_thread.start()
            backend = "alsa"
        else:
            raise RuntimeError(
                "No audio backend available: install PortAudio (sounddevice) or ALSA tools (arecord/aplay)."
            )

        log.info(
            "Audio started [%s] (mic=%s @ %dHz, speaker=%s @ %dHz, half_duplex=%s)",
            backend,
            self.input_device if self.input_device is not None else "default",
            INPUT_SAMPLE_RATE,
            self.output_device if self.output_device is not None else "default",
            OUTPUT_SAMPLE_RATE,
            self.half_duplex,
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._use_alsa:
            self.clear_playback()
            self._alsa_play_queue.put(None)
            if self._arecord_proc is not None and self._arecord_proc.poll() is None:
                try:
                    self._arecord_proc.terminate()
                except Exception:
                    pass
            for t in (self._capture_thread, self._playback_thread):
                if t is not None and t.is_alive():
                    t.join(timeout=2.0)
            self._capture_thread = None
            self._playback_thread = None
            self._arecord_proc = None
            return

        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._in_stream = None
        self._out_stream = None
        self.clear_playback()

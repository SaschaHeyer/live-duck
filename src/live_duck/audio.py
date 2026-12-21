"""Low-latency PCM audio capture (16 kHz) and playback (24 kHz) via sounddevice."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)

INPUT_SAMPLE_RATE = 16_000   # Gemini Live expects 16 kHz, 16-bit mono PCM
OUTPUT_SAMPLE_RATE = 24_000  # Gemini Live outputs 24 kHz, 16-bit mono PCM
CHANNELS = 1
CHUNK_MS = 40                # 40 ms frames = 640 samples @ 16 kHz
INPUT_BLOCKSIZE = int(INPUT_SAMPLE_RATE * CHUNK_MS / 1000)


def list_audio_devices() -> str:
    """Return a formatted list of available audio input/output devices."""
    return str(sd.query_devices())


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
        self._loop: asyncio.AbstractEventLoop | None = None
        self._in_stream: sd.RawInputStream | None = None
        self._out_stream: sd.RawOutputStream | None = None

    @property
    def is_speaking(self) -> bool:
        return bool(self._play_buffer) or (time.monotonic() < self._speaking_until)

    def enqueue_playback(self, pcm_24k: bytes) -> None:
        """Append 24 kHz 16-bit mono PCM bytes to the speaker buffer."""
        if not pcm_24k:
            return
        self._play_buffer.extend(pcm_24k)
        # Keep speaking gate active for the buffered duration + tail
        buffered_sec = len(self._play_buffer) / (OUTPUT_SAMPLE_RATE * 2)
        self._speaking_until = time.monotonic() + buffered_sec + self.echo_tail_sec

    def clear_playback(self) -> None:
        """Immediately flush queued audio (e.g. on user barge-in/interruption)."""
        self._play_buffer.clear()
        self._speaking_until = 0.0

    def _on_mic(self, indata: Any, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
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

    def _on_speaker(self, outdata: Any, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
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

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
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
        log.info(
            "Audio started (mic=%s @ %dHz, speaker=%s @ %dHz, half_duplex=%s)",
            self.input_device if self.input_device is not None else "default",
            INPUT_SAMPLE_RATE,
            self.output_device if self.output_device is not None else "default",
            OUTPUT_SAMPLE_RATE,
            self.half_duplex,
        )

    def stop(self) -> None:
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

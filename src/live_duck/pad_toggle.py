"""Gamepad button toggle daemon for Microduck Live Voice Mode.

Subscribes to `padd`'s read-only raw input tap (`/run/padd/pad.sock`) and toggles
`live-duck` ON / OFF whenever the configured button is pressed (default: `BTN_WEST`,
code 308 / 0x134 — physical **Y** on a Nintendo Switch Pro Controller, which is
unbound by default in `padd`).
"""

from __future__ import annotations

import json
import logging
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_PAD_SOCKET = "/run/padd/pad.sock"
EV_KEY = 1
BTN_TOGGLE_CODE = 0x132  # 306: BTN_C (physical Y on Switch Pro Controller clone, unbound in padd)
BTN_WEST_CODE = BTN_TOGGLE_CODE
CHIME_SAMPLE_RATE = 24_000


def synthesize_chime(notes_hz: list[float], note_sec: float = 0.09, volume: float = 0.28) -> bytes:
    """Synthesize a clean multi-note sine chime as 24 kHz 16-bit mono PCM."""
    parts: list[np.ndarray] = []
    n_samples = int(CHIME_SAMPLE_RATE * note_sec)
    fade = min(int(CHIME_SAMPLE_RATE * 0.012), n_samples // 4)
    env = np.ones(n_samples, dtype=np.float32)
    if fade > 0:
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    t = np.arange(n_samples, dtype=np.float32) / CHIME_SAMPLE_RATE
    gap = np.zeros(int(CHIME_SAMPLE_RATE * 0.02), dtype=np.float32)

    for idx, freq in enumerate(notes_hz):
        tone = np.sin(2.0 * np.pi * freq * t) * env * volume
        parts.append(tone)
        if idx < len(notes_hz) - 1:
            parts.append(gap)

    wave = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    pcm = np.clip(wave * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def play_chime(notes_hz: list[float], output_device: int | str | None = None) -> None:
    """Play a brief feedback chime via ALSA `aplay` (no-op if unavailable)."""
    if not shutil.which("aplay"):
        return
    pcm = synthesize_chime(notes_hz)
    cmd = [
        "aplay",
        "-q",
        "-t", "raw",
        "-f", "S16_LE",
        "-r", str(CHIME_SAMPLE_RATE),
        "-c", "1",
    ]
    if output_device is not None:
        cmd.extend(["-D", str(output_device)])
    try:
        subprocess.run(cmd, input=pcm, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0, check=False)
    except Exception:
        log.debug("Chime playback failed", exc_info=True)


def extract_key_presses(message: dict[str, Any]) -> list[tuple[int, str]]:
    """Return `(code, name)` for every key-down event in a `pad.report` frame."""
    if message.get("method") != "pad.report":
        return []
    params = message.get("params")
    if not isinstance(params, dict) or params.get("report") != "frame":
        return []
    events = params.get("events")
    if not isinstance(events, list):
        return []
    pressed: list[tuple[int, str]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if ev.get("kind") == EV_KEY and ev.get("value") == 1:
            code = ev.get("code")
            if isinstance(code, int):
                pressed.append((code, str(ev.get("name", code))))
    return pressed


class LiveDuckPadToggle:
    """Watches `padd`'s input tap and toggles a `live-duck` child process."""

    def __init__(
        self,
        button_code: int = BTN_WEST_CODE,
        pad_socket: str = DEFAULT_PAD_SOCKET,
        live_duck_args: list[str] | None = None,
        output_device: int | str | None = None,
        debounce_sec: float = 0.5,
    ) -> None:
        self.button_code = button_code
        self.pad_socket = pad_socket
        self.live_duck_args = list(live_duck_args or [])
        self.output_device = output_device
        self.debounce_sec = debounce_sec

        self._proc: subprocess.Popen[bytes] | None = None
        self._last_toggle: float = 0.0
        self._stopping = False

    @property
    def is_running(self) -> bool:
        if self._proc is None:
            return False
        if self._proc.poll() is not None:
            rc = self._proc.returncode
            log.info("live-duck process exited with code %s", rc)
            self._proc = None
            if rc != 0:
                play_chime([330.0, 220.0], note_sec=0.12, output_device=self.output_device)
            return False
        return True

    def start_live_duck(self) -> None:
        if self.is_running:
            return
        log.info("Starting Live Voice Mode...")
        play_chime([523.25, 783.99], output_device=self.output_device)  # C5 -> G5 (ON)
        cmd = [sys.executable, "-m", "live_duck.cli", *self.live_duck_args]
        self._proc = subprocess.Popen(cmd, env=os.environ.copy())
        log.info("Live Voice Mode ON (pid=%d)", self._proc.pid)

    def stop_live_duck(self, chime: bool = True) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                log.info("Stopping Live Voice Mode (pid=%d)...", proc.pid)
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            log.info("Live Voice Mode OFF")
        if chime:
            play_chime([783.99, 523.25], output_device=self.output_device)  # G5 -> C5 (OFF)

    def toggle(self) -> bool:
        now = time.monotonic()
        if now - self._last_toggle < self.debounce_sec:
            return self.is_running
        self._last_toggle = now
        if self.is_running:
            self.stop_live_duck(chime=True)
            return False
        self.start_live_duck()
        return True

    def _handle_line(self, line: str) -> None:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return
        for code, name in extract_key_presses(msg):
            log.info("Pad button pressed: %s (code=%d / 0x%x)", name, code, code)
            if code == self.button_code:
                self.toggle()

    def run_forever(self) -> None:
        def _on_signal(signum: int, _frame: Any) -> None:
            log.info("Received signal %d; shutting down", signum)
            self._stopping = True

        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)

        log.info(
            "Watching %s for button code %d (0x%x) to toggle Live Voice Mode",
            self.pad_socket,
            self.button_code,
            self.button_code,
        )

        try:
            while not self._stopping:
                if not Path(self.pad_socket).exists():
                    time.sleep(1.0)
                    continue
                sock: socket.socket | None = None
                try:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.settimeout(5.0)
                    sock.connect(self.pad_socket)
                    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "pad.input"}) + "\n"
                    sock.sendall(req.encode("utf-8"))
                    sock.setblocking(False)
                    log.info("Connected to padd tap at %s", self.pad_socket)

                    buf = bytearray()
                    while not self._stopping:
                        # Reap child if it exited on its own
                        _ = self.is_running
                        ready, _, _ = select.select([sock], [], [], 1.0)
                        if not ready:
                            continue
                        chunk = sock.recv(4096)
                        if not chunk:
                            log.warning("padd tap socket closed; reconnecting...")
                            break
                        buf.extend(chunk)
                        while True:
                            nl = buf.find(b"\n")
                            if nl < 0:
                                break
                            raw_line = bytes(buf[:nl])
                            del buf[: nl + 1]
                            if raw_line:
                                self._handle_line(raw_line.decode("utf-8", errors="replace"))
                except OSError as exc:
                    if not self._stopping:
                        log.warning("padd tap connection error (%s); retrying in 2s", exc)
                        time.sleep(2.0)
                finally:
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
        finally:
            self.stop_live_duck(chime=False)

"""Gamepad button toggle daemon for Microduck Live Voice Mode.

Subscribes to `padd`'s read-only raw input tap (`/run/padd/pad.sock`) and toggles
`live-duck` ON / OFF whenever the configured button is pressed (default: `BTN_C`,
code 306 / 0x132 — physical **Y** on Sascha's Switch Pro Controller, which is
unbound by default in `padd`).

Runs `LiveDuckSession` in-process on a background asyncio thread so `google-genai`
is imported once at daemon boot and toggling ON connects in ~0.5 s instead of
waiting for a cold Python startup.
"""

from __future__ import annotations

import asyncio
import json
import logging
import select
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any

from live_duck.audio import play_chime, play_duck_sound, synthesize_chime  # noqa: F401
from live_duck.session import LiveDuckConfig, LiveDuckSession

log = logging.getLogger(__name__)

DEFAULT_PAD_SOCKET = "/run/padd/pad.sock"
EV_KEY = 1
BTN_TOGGLE_CODE = 0x132  # 306: BTN_C (physical Y on Switch Pro Controller clone, unbound in padd)
BTN_WEST_CODE = BTN_TOGGLE_CODE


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
    """Watches `padd`'s input tap and toggles an in-process `LiveDuckSession`."""

    def __init__(
        self,
        config: LiveDuckConfig,
        button_code: int = BTN_TOGGLE_CODE,
        pad_socket: str = DEFAULT_PAD_SOCKET,
        debounce_sec: float = 0.5,
    ) -> None:
        self.config = config
        self.button_code = button_code
        self.pad_socket = pad_socket
        self.debounce_sec = debounce_sec

        self._session_thread: threading.Thread | None = None
        self._session_loop: asyncio.AbstractEventLoop | None = None
        self._session_task: asyncio.Task[Any] | None = None
        self._lock = threading.Lock()
        self._last_toggle: float = 0.0
        self._stopping = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._session_thread is not None and self._session_thread.is_alive()

    def _run_session_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        failed = False
        try:
            session = LiveDuckSession(self.config)
            task = loop.create_task(session.run())
            with self._lock:
                self._session_loop = loop
                self._session_task = task
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            log.info("Live Voice Mode stopped")
        except Exception:
            failed = True
            log.exception("Live Voice Mode session error")
        finally:
            with self._lock:
                self._session_loop = None
                self._session_task = None
            try:
                loop.close()
            except Exception:
                pass
            if failed and not self._stopping:
                play_chime([330.0, 220.0], note_sec=0.14, output_device=self.config.output_device)

    def start_live_duck(self) -> None:
        if self.is_running:
            return
        log.info("Starting Live Voice Mode (in-process)...")
        t = threading.Thread(target=self._run_session_thread, name="live-duck-session", daemon=True)
        with self._lock:
            self._session_thread = t
        t.start()

    def stop_live_duck(self, chime: bool = True) -> None:
        with self._lock:
            loop = self._session_loop
            task = self._session_task
            thread = self._session_thread
        if loop is not None and task is not None:
            log.info("Stopping Live Voice Mode...")
            loop.call_soon_threadsafe(task.cancel)
        if thread is not None and thread.is_alive():
            thread.join(timeout=4.0)
        with self._lock:
            self._session_thread = None
        if chime:
            if not play_duck_sound("coo", output_device=self.config.output_device):
                play_chime([783.99, 523.25], output_device=self.config.output_device)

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
            "Watching %s for button code %d (0x%x) to toggle Live Voice Mode (instant in-process)",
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

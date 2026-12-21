"""Command-line entrypoint for live-duck."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from live_duck.audio import list_audio_devices
from live_duck.memory import DEFAULT_MEMORY_PATH, MemoryStore
from live_duck.session import (
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_VOICE,
    LiveDuckConfig,
    LiveDuckSession,
)
from live_duck.speaker import (
    DEFAULT_SPEAKERS_PATH,
    SpeakerStore,
    record_enrollment_audio,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="live-duck",
        description="Real-time Gemini Live voice, memory, speaker ID & robot control for Microduck.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
        help=f"Gemini Live model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--voice",
        default=os.environ.get("GEMINI_VOICE", DEFAULT_VOICE),
        help=f"Prebuilt Gemini voice name, e.g. Puck, Charon, Kore, Fenrir, Aoede (default: {DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--system-prompt",
        default=os.environ.get("DUCK_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        help="System instruction for the duck persona.",
    )
    parser.add_argument(
        "--input-device",
        default=None,
        help="Input audio device index or name (see --list-devices).",
    )
    parser.add_argument(
        "--output-device",
        default=None,
        help="Output audio device index or name (see --list-devices).",
    )
    parser.add_argument(
        "--half-duplex",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mute mic while duck is speaking to prevent speaker echo (default: on).",
    )
    parser.add_argument(
        "--dry-run-robot",
        action="store_true",
        default=None,
        help="Force dry-run mode for robotctl commands even on the Microduck.",
    )
    parser.add_argument(
        "--memory-file",
        type=Path,
        default=Path(os.environ.get("DUCK_MEMORY_FILE", str(DEFAULT_MEMORY_PATH))),
        help=f"Path to persistent memory JSON (default: {DEFAULT_MEMORY_PATH}).",
    )
    parser.add_argument(
        "--speakers-file",
        type=Path,
        default=Path(os.environ.get("DUCK_SPEAKERS_FILE", str(DEFAULT_SPEAKERS_PATH))),
        help=f"Path to enrolled speakers JSON (default: {DEFAULT_SPEAKERS_PATH}).",
    )
    parser.add_argument(
        "--speaker-threshold",
        type=float,
        default=0.72,
        help="Cosine similarity threshold for speaker recognition (default: 0.72).",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=float(os.environ.get("DUCK_VIDEO_FPS", "1.0")),
        help="Continuous eye-camera vision frame rate in fps (default: 1.0; 0 disables continuous video).",
    )
    parser.add_argument(
        "--eye-contact",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-enable Microduck's native 8 Hz NPU person eye-contact/following during Live Mode (default: on).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    sub = parser.add_subparsers(dest="command")

    p_enroll = sub.add_parser("enroll", help="Enroll a speaker's voiceprint from the microphone.")
    p_enroll.add_argument("name", help="Person's name to enroll (e.g. Sascha).")
    p_enroll.add_argument(
        "--duration",
        type=float,
        default=6.0,
        help="Recording duration in seconds (default: 6.0).",
    )

    p_speakers = sub.add_parser("speakers", help="List or remove enrolled speakers.")
    p_speakers.add_argument("--remove", metavar="NAME", help="Remove an enrolled speaker.")

    p_ui = sub.add_parser("ui", help="Launch the local Microduck Voice ID Studio web UI.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765).")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")

    p_mem = sub.add_parser("memories", help="View or clear Microduck's saved memories.")
    p_mem.add_argument("--clear", action="store_true", help="Clear all saved memories.")

    p_pad = sub.add_parser(
        "pad-toggle",
        help="Watch Microduck's gamepad and toggle Live Voice Mode on a button press.",
    )
    p_pad.add_argument(
        "--button-code",
        type=lambda v: int(v, 0),
        default=0x132,
        help="Linux EV_KEY button code to toggle Live Mode (default: 0x132 / 306 = BTN_C, physical Y on Switch Pro).",
    )
    p_pad.add_argument(
        "--pad-socket",
        default="/run/padd/pad.sock",
        help="Path to padd's input tap socket (default: /run/padd/pad.sock).",
    )

    return parser.parse_args(argv)


def _coerce_device(val: str | None) -> int | str | None:
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return val


def _load_dotenv_files() -> None:
    """Load key=value pairs from ~/.live-duck/.env and ./.env without overriding env."""
    for candidate in (Path.home() / ".live-duck" / ".env", Path.cwd() / ".env"):
        if not candidate.is_file():
            continue
        try:
            for raw in candidate.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_files()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.list_devices:
        print(list_audio_devices())
        return 0

    if args.command == "enroll":
        store = SpeakerStore(path=args.speakers_file)
        print(
            f"Recording {args.duration:.0f}s for '{args.name}' — speak naturally now..."
        )
        pcm = record_enrollment_audio(
            duration_sec=args.duration,
            input_device=_coerce_device(args.input_device),
        )
        if store.enroll(args.name, pcm):
            print(f"Enrolled '{args.name}'! Saved to {store.path}")
            return 0
        print(
            "Error: not enough speech detected. Try speaking louder or closer to the mic.",
            file=sys.stderr,
        )
        return 1

    if args.command == "speakers":
        store = SpeakerStore(path=args.speakers_file)
        if args.remove:
            if store.remove(args.remove):
                print(f"Removed speaker '{args.remove}'.")
                return 0
            print(f"Speaker '{args.remove}' not found.", file=sys.stderr)
            return 1
        if store.names:
            print("Enrolled speakers:", ", ".join(store.names))
        else:
            print("No speakers enrolled yet. Run: live-duck enroll <name>")
        return 0

    if args.command == "ui":
        from .web import run_voice_id_ui

        run_voice_id_ui(
            host=args.host,
            port=args.port,
            speakers_path=args.speakers_file,
            open_browser=not args.no_browser,
        )
        return

    if args.command == "memories":
        mem = MemoryStore(path=args.memory_file)
        if args.clear:
            mem.clear()
            print("Cleared all saved memories.")
            return 0
        print(mem.format_all())
        return 0

    if args.command == "pad-toggle":
        from live_duck.pad_toggle import LiveDuckPadToggle

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            print(
                "Error: set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment or ~/.live-duck/.env.",
                file=sys.stderr,
            )
            return 2

        config = LiveDuckConfig(
            api_key=api_key,
            model=args.model,
            voice=args.voice,
            system_prompt=args.system_prompt,
            input_device=_coerce_device(args.input_device),
            output_device=_coerce_device(args.output_device),
            half_duplex=args.half_duplex,
            dry_run_robot=True if args.dry_run_robot else None,
            memory_path=args.memory_file,
            speakers_path=args.speakers_file,
            speaker_threshold=args.speaker_threshold,
            video_fps=args.video_fps,
            eye_contact=args.eye_contact,
        )
        daemon = LiveDuckPadToggle(
            config=config,
            button_code=args.button_code,
            pad_socket=args.pad_socket,
        )
        daemon.run_forever()
        return 0

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print(
            "Error: set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment.",
            file=sys.stderr,
        )
        return 2

    config = LiveDuckConfig(
        api_key=api_key,
        model=args.model,
        voice=args.voice,
        system_prompt=args.system_prompt,
        input_device=_coerce_device(args.input_device),
        output_device=_coerce_device(args.output_device),
        half_duplex=args.half_duplex,
        dry_run_robot=True if args.dry_run_robot else None,
        memory_path=args.memory_file,
        speakers_path=args.speakers_file,
        speaker_threshold=args.speaker_threshold,
        video_fps=args.video_fps,
        eye_contact=args.eye_contact,
    )

    session = LiveDuckSession(config)
    try:
        asyncio.run(session.run())
    except KeyboardInterrupt:
        print("\nBye! Quack!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

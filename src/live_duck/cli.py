"""Command-line entrypoint for live-duck."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from live_duck.audio import list_audio_devices
from live_duck.session import (
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_VOICE,
    LiveDuckConfig,
    LiveDuckSession,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="live-duck",
        description="Real-time Gemini Live voice & robot control for Pollen Robotics Microduck.",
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
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def _coerce_device(val: str | None) -> int | str | None:
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return val


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.list_devices:
        print(list_audio_devices())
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
    )

    session = LiveDuckSession(config)
    try:
        asyncio.run(session.run())
    except KeyboardInterrupt:
        print("\nBye! Quack!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

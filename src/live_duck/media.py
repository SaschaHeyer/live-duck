"""Pure-NumPy camera UYVY->PNG decoder and melodic duck song synthesizer.

Zero extra dependencies (no Pillow/OpenCV required on minimal Yocto Microduck OS).
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

from live_duck.audio import OUTPUT_SAMPLE_RATE


def uyvy_to_rgb(raw: bytes, width: int, height: int, rotate: int = 0) -> np.ndarray:
    """Decode raw UYVY (4:2:2) camera bytes to uint8 RGB (H, W, 3) and apply rotation."""
    expected = width * height * 2
    if len(raw) < expected:
        raise ValueError(f"UYVY buffer too short: got {len(raw)}, need {expected}")

    buf = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(height, width // 2, 4)
    u = buf[:, :, 0].astype(np.float32) - 128.0
    y0 = buf[:, :, 1].astype(np.float32)
    v = buf[:, :, 2].astype(np.float32) - 128.0
    y1 = buf[:, :, 3].astype(np.float32)

    y = np.empty((height, width), dtype=np.float32)
    y[:, 0::2] = y0
    y[:, 1::2] = y1
    u_full = np.repeat(u, 2, axis=1)
    v_full = np.repeat(v, 2, axis=1)

    r = np.clip(y + 1.402 * v_full, 0, 255).astype(np.uint8)
    g = np.clip(y - 0.344136 * u_full - 0.714136 * v_full, 0, 255).astype(np.uint8)
    b = np.clip(y + 1.772 * u_full, 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)

    rot = rotate % 360
    if rot == 90:
        rgb = np.rot90(rgb, k=-1)
    elif rot == 180:
        rgb = np.rot90(rgb, k=2)
    elif rot == 270:
        rgb = np.rot90(rgb, k=1)
    return np.ascontiguousarray(rgb)


def downsample_rgb(rgb: np.ndarray, max_dim: int = 640) -> np.ndarray:
    """Fast integer-stride downsample keeping aspect ratio within `max_dim`."""
    h, w, _ = rgb.shape
    longest = max(h, w)
    if longest <= max_dim:
        return rgb
    step = max(2, (longest + max_dim - 1) // max_dim)
    return np.ascontiguousarray(rgb[::step, ::step, :])


def encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Encode a uint8 (H, W, 3) RGB array as a valid PNG using stdlib zlib."""
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3), got {rgb.dtype} {rgb.shape}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    # Filter byte 0 (None) per scanline
    rows = np.concatenate(
        [np.zeros((h, 1), dtype=np.uint8), rgb.reshape(h, w * 3)], axis=1
    )
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(rows.tobytes(), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


# Note frequencies (Hz) for built-in solo duck songs
_NOTES: dict[str, float] = {
    "R": 0.0,
    "C4": 261.63,
    "D4": 293.66,
    "E4": 329.63,
    "F4": 349.23,
    "G4": 392.00,
    "A4": 440.00,
    "Bb4": 466.16,
    "B4": 493.88,
    "C5": 523.25,
    "D5": 587.33,
    "E5": 659.25,
    "F5": 698.46,
    "G5": 783.99,
    "A5": 880.00,
}

# Each melody is a list of (note_name, beats)
DUCK_SONGS: dict[str, tuple[float, list[tuple[str, float]]]] = {
    "ode_to_joy": (
        132.0,
        [
            ("E4", 1), ("E4", 1), ("F4", 1), ("G4", 1),
            ("G4", 1), ("F4", 1), ("E4", 1), ("D4", 1),
            ("C4", 1), ("C4", 1), ("D4", 1), ("E4", 1),
            ("E4", 1.5), ("D4", 0.5), ("D4", 2),
        ],
    ),
    "happy_birthday": (
        126.0,
        [
            ("C4", 0.75), ("C4", 0.25), ("D4", 1), ("C4", 1), ("F4", 1), ("E4", 2),
            ("C4", 0.75), ("C4", 0.25), ("D4", 1), ("C4", 1), ("G4", 1), ("F4", 2),
            ("C4", 0.75), ("C4", 0.25), ("C5", 1), ("A4", 1), ("F4", 1), ("E4", 1), ("D4", 1.5),
            ("Bb4", 0.75), ("Bb4", 0.25), ("A4", 1), ("F4", 1), ("G4", 1), ("F4", 2),
        ],
    ),
    "twinkle": (
        120.0,
        [
            ("C4", 1), ("C4", 1), ("G4", 1), ("G4", 1),
            ("A4", 1), ("A4", 1), ("G4", 2),
            ("F4", 1), ("F4", 1), ("E4", 1), ("E4", 1),
            ("D4", 1), ("D4", 1), ("C4", 2),
        ],
    ),
    "jingle_bells": (
        142.0,
        [
            ("E4", 1), ("E4", 1), ("E4", 2),
            ("E4", 1), ("E4", 1), ("E4", 2),
            ("E4", 1), ("G4", 1), ("C4", 1.5), ("D4", 0.5), ("E4", 3),
        ],
    ),
    "duck_march": (
        148.0,
        [
            ("C4", 0.5), ("E4", 0.5), ("G4", 1), ("C5", 1),
            ("A4", 0.5), ("G4", 0.5), ("E4", 1), ("G4", 1),
            ("F4", 0.5), ("E4", 0.5), ("D4", 0.5), ("F4", 0.5), ("E4", 1), ("C4", 2),
        ],
    ),
}


def synthesize_duck_song(song: str = "ode_to_joy", volume: float = 0.75) -> tuple[str, bytes]:
    """Synthesize a playful quacky duck-formant melody as 24 kHz 16-bit mono PCM."""
    key = song.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "birthday": "happy_birthday",
        "joy": "ode_to_joy",
        "beethoven": "ode_to_joy",
        "star": "twinkle",
        "lullaby": "twinkle",
        "jingle": "jingle_bells",
        "christmas": "jingle_bells",
        "march": "duck_march",
        "random": "duck_march",
        "default": "ode_to_joy",
    }
    key = aliases.get(key, key)
    if key not in DUCK_SONGS:
        key = "ode_to_joy"

    bpm, score = DUCK_SONGS[key]
    beat_sec = 60.0 / bpm
    sr = OUTPUT_SAMPLE_RATE
    parts: list[np.ndarray] = [np.zeros(int(sr * 0.10), dtype=np.float32)]
    gap = np.zeros(int(sr * 0.035), dtype=np.float32)

    for note_name, beats in score:
        freq = _NOTES.get(note_name, 0.0)
        dur = max(0.06, beats * beat_sec - 0.035)
        n = int(sr * dur)
        if freq <= 0.0:
            parts.append(np.zeros(n, dtype=np.float32))
            continue

        t = np.arange(n, dtype=np.float32) / sr
        # Slight upward "quack" pitch bend on the attack + warm duck harmonics
        bend = 1.0 - 0.045 * np.exp(-t * 28.0)
        phase = 2.0 * np.pi * freq * np.cumsum(bend) / sr
        wave = (
            0.55 * np.sin(phase)
            + 0.30 * np.sin(2.0 * phase)
            + 0.18 * np.sin(3.0 * phase)
            + 0.09 * np.sin(5.0 * phase)
        )
        # Nasal quack envelope: fast punchy attack, gentle decay
        attack = min(int(sr * 0.015), max(1, n // 5))
        release = min(int(sr * 0.035), max(1, n // 4))
        env = np.exp(-t * 1.4).astype(np.float32)
        env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
        env[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)

        parts.append(np.tanh(wave * 1.35) * env * volume)
        parts.append(gap)

    full = np.concatenate(parts)
    pcm = np.clip(full * 32767.0, -32768, 32767).astype(np.int16)
    return key, pcm.tobytes()

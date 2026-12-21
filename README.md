# live-duck 🦆🎙️

Real-time voice conversation (and physical robot actions) for the **Pollen Robotics Microduck** powered by the **Gemini Live API**.

- **Bidirectional real-time audio:** streams 16 kHz mono PCM from the Microduck's microphones to Gemini Live and plays 24 kHz mono PCM responses out of its speaker.
- **Built-in echo gating (`--half-duplex`):** mutes the mic while the duck is speaking so it doesn't hear itself on the 25 cm body (disable with `--no-half-duplex` when using headphones or PipeWire/PulseAudio AEC).
- **Native Microduck tool calling:** Gemini Live can invoke real `robotctl` commands (`quack`, `robot do <skill/emotion>`, `policy list`, `health --json`). Automatically runs in dry-run mode on macOS/Linux laptops without `robotctl`.

## Quickstart (test on your laptop right now)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

export GEMINI_API_KEY="your-api-key"
live-duck
```

With headphones on your laptop, you can enable full-duplex barge-in:

```bash
live-duck --no-half-duplex
```

## Running on the Microduck

SSH into your Microduck (Rockchip RK3566 Linux):

```bash
git clone https://github.com/saschaheyer/live-duck.git
cd live-duck
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Check available ALSA mic/speaker devices
live-duck --list-devices

# Run live-duck
export GEMINI_API_KEY="your-api-key"
live-duck
```

If you need to pick a specific ALSA device:

```bash
live-duck --input-device 1 --output-device 1
```

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--model` | `gemini-2.5-flash-native-audio-preview-12-2025` | Gemini Live model ID (or `GEMINI_MODEL` env) |
| `--voice` | `Puck` | Voice name (`Puck`, `Charon`, `Kore`, `Fenrir`, `Aoede`) |
| `--half-duplex` / `--no-half-duplex` | `--half-duplex` | Gate mic while duck speaks to avoid speaker echo |
| `--input-device` / `--output-device` | system default | Audio device index or name |
| `--list-devices` | — | Print available audio devices and exit |
| `--dry-run-robot` | auto | Force dry-run mode for `robotctl` calls |
| `-v, --verbose` | off | Debug logging |

## License

MIT

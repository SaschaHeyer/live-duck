<div align="center">

<img src="assets/microduck-talk.gif" alt="Microduck talking with magenta listening LED" width="180" />

# live-duck

**Give your 25 cm Pollen Robotics Microduck a real-time Gemini Live voice, offline Voice ID, long-term memory, and a one-button gamepad toggle.**

[![Gemini Live](https://img.shields.io/badge/Gemini_3.1_Flash_Live-v1beta-8b5cf6?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Microduck](https://img.shields.io/badge/Pollen_Robotics-Microduck_RK3566-f97316?style=for-the-badge)](https://github.com/pollen-robotics/microduck)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge)](LICENSE)

<br />

<img src="assets/hero-sit-demo.gif" alt="Illustrated Microduck sitting down on voice command: Hey duck, sit down!" width="540" />

*Press **Y** on your Pro Controller → face LED turns **magenta**, head perks up with **`curious`**, duck chirps **`greet`** — say **"Hey duck, sit down!"** in English or German.*

</div>

---

## Why this exists

The [Pollen Robotics Microduck](https://github.com/pollen-robotics/microduck) already walks, sits, kicks, picks things up, and quacks on a tiny Rockchip RK3566 Linux board. **`live-duck`** turns it into an expressive desk companion with sub-second voice conversation and real physical agency — **zero cloud backend required, runs natively on the duck itself**:

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🎙️ Real-Time Bidirectional Voice</h3>
      Streams 16 kHz mono PCM from the Microduck's PDM face-mic straight into <b>Gemini 3.1 Flash Live</b> and plays 24 kHz PCM responses out of the RK809 speaker — with a built-in <code>16× tanh</code> soft-limiting preamp for the quiet PDM mic and half-duplex echo gating.
    </td>
    <td width="50%" valign="top">
      <h3>🎮 One-Button Pro Controller Toggle</h3>
      A lightweight <code>systemd</code> daemon subscribes to <code>padd</code>'s read-only tap socket (<code>/run/padd/pad.sock</code>). Press <b>Y</b> to toggle Live Mode ON/OFF in <b>~0.3 s</b> (preloaded in-process) — <b>zero API tokens</b> while idle, zero interference with driving.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🪪 Offline Voice ID + Memory</h3>
      Pure-NumPy MFCC + delta-MFCC voiceprints (no PyTorch!) recognize enrolled speakers locally in milliseconds and inject person-specific memories into Gemini Live. Includes a local <b>Voice ID Studio</b> web UI (<code>live-duck ui</code>).
    </td>
    <td width="50%" valign="top">
      <h3>🦆 23 Native Robot, Vision, Game &amp; Memory Tools + Beak Lip-Sync</h3>
      Gemini Live sees through the duck's eye camera, plays Hide-and-Seek (<em>Verstecken spielen</em>) with ToF obstacle avoidance + NPU person detection, flaps the orange hinged beak in real time while speaking, streams <code>robotd.sock</code> walking intents, sings duck-synth melodies, wanders autonomously, reads lifetime vetbook stats, triggers all 13 emotions, and remembers facts on disk.
    </td>
  </tr>
</table>

---

## What you can say to your duck

Works naturally in **English** and **German** (auto-detected by Gemini Live):

| Say this… | Tool called | What happens on the Microduck |
| :--- | :--- | :--- |
| *"What do you see?"* / *"What am I holding?"* | Continuous **1 fps** eye-camera feed (+ `see()`) | Streams upright `426×240` PNG frames continuously at 1 fps with sliding-window context compression (`--video-fps 0` for audio-only) |
| *"Lass uns Verstecken spielen!"* / *"Play hide and seek!"* | `play_hide_and_seek` / `found_hider` / `keep_searching` | Yellow LED + looks down to count, then switches to cyan searchlight, explores the room with `tofd` obstacle avoidance + NPU person detector + Gemini vision to tell the hider apart from bystanders, and celebrates with green LED + `excited` + `quack()`! |
| *"Walk forward 2 steps"* / *"Turn left"* / *"Geh vorwärts"* | `walk("forward", 1.5)` | Streams safe `robot.move` velocity intents to `/run/robotd.sock` and auto-stops with `robot.stop` |
| *"Hinsetzen!"* / *"Sit down"* / *"Stand up"* | `sit_or_stand()` | Runs `robotctl robot do sit_toggle` |
| *"Sing a song!"* / *"Sing Happy Birthday!"* | `sing("happy_birthday")` | Plays a quacky duck-formant melody while lip-syncing the hinged beak in real time (or joins multi-duck `chorale`) |
| *"Wander around on your own"* / *"Stop wandering"* | `set_autonomous(True)` | Toggles `robotctl autonomous on/off` (`autod` exploration + ToF obstacle avoidance) |
| *"Follow me!"* / *"Folg mir!"* | `follow("person")` | Enables native person/duck tracking (`robot.follow`) or vision-guided `see()` + `walk()` fallback |
| *"How far have you walked in your life?"* | `get_vetbook()` | Reads lifetime distance walked, hours awake, falls, and personal records via `robotctl vetbook --json` |
| *Automatic whenever the duck speaks* | `robot.mouth` (20 Hz) | Syncs the orange hinged beak to Gemini's live 24 kHz audio loudness and closes cleanly when done |
| *"Mach dein Licht blau!"* / *"Turn off your light"* | `set_flashlight("on", "blue")` | Controls the face RGB LED (`white`, `red`, `green`, `blue`, `yellow`, `cyan`, `magenta`) |
| *"Schau nach links / oben!"* / *"Look right"* | `look("left")` | Points the head via `robotctl robot look X Y Z` |
| *"Mach eine Rolle!"* / *"Kick left!"* / *"Pick it up!"* | `do_action("roulade")` | Triggers `roulade`, `kick_left`, `kick_right`, `ground_pick` |
| *Spontaneous reactions* | `do_action("excited")` | Expresses all 13 built-in emotions (`excited`, `curious`, `laugh`, `yes`, `no`, `sad`, `angry`, …) |
| *"Quack!"* | `quack()` | Plays the duck's unique serial-seeded `robotctl quack` |
| *"How's your battery?"* | `get_robot_health()` | Reads live battery %, motor & CPU temperatures via `robotctl health --json` |
| *"Remember I love espresso"* / *"Who is talking?"* | `remember_fact` / `Voice ID` | Identifies enrolled speakers locally & persists memories in `~/.live-duck/memory.json` |

---

## Architecture

```mermaid
flowchart LR
    Pad["🎮 Pro Controller (Y button)"] -->|"/run/padd/pad.sock"| Toggle["live-duck pad-toggle<br/>(systemd daemon)"]
    Toggle -->|"instant in-process toggle"| Session["LiveDuckSession<br/>(Gemini 3.1 Flash Live v1beta)"]

    Mic["🎙️ Face PDM Mic<br/>arecord · 16 kHz · 16× tanh preamp"] --> Session
    Session -->|"24 kHz PCM · EBUSY retry"| Spk["🔊 RK809 Speaker<br/>aplay + half-duplex gate"]

    Mic --> VoiceID["🪪 SpeakerStore<br/>MFCC cosine Voice ID"]
    VoiceID -->|"[Voice ID: Sascha]"| Session

    Session <--> Memory["🧠 MemoryStore<br/>~/.live-duck/memory.json"]
    Session -->|"quack · sit · look · flashlight · emotions"| Robot["🦆 robotctl → robotd<br/>15× Dynamixel XL330 + RGB LED"]
```

---

## Quickstart (try on your laptop first)

On macOS / Linux laptops without `robotctl`, robot actions automatically run in safe **dry-run mode** so you can test voice, Voice ID, and memory immediately:

```bash
git clone https://github.com/SaschaHeyer/live-duck.git
cd live-duck
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

export GEMINI_API_KEY="your-gemini-api-key"

# Optional: enroll voices in the local Voice ID Studio web UI
live-duck ui

# Start talking (add --no-half-duplex if using headphones)
live-duck
```

---

## Deploying directly onto the Microduck (RK3566 Yocto OS)

Microduck OS ships as a minimal aarch64 Yocto image (no Python, no `libportaudio`, exclusive ALSA playback). `live-duck` handles all of this automatically with its native ALSA `arecord`/`aplay` backend and `uv`-managed Python 3.12 runtime on the persistent 49 GB `/var/lib/robot` partition.

### 1. Connect the duck to Wi-Fi over Bluetooth (no opening the head!)

```bash
uvx duckctl scan
uvx duckctl setup-code add   # scan the QR code on the duck's label
uvx duckctl --name duck-XXXX wifi connect "<SSID>" --psk "<PASSWORD>"
uvx duckctl --name duck-XXXX ip
```

### 2. Unlock Wi-Fi SSH

On shipping images, SSH over Wi-Fi is closed by default. Hold the **face RESET pinhole** (bottom-left of the face) for **5 seconds** with a pin until the duck honks and the network LED blinks blue (opens SSH for 30 minutes; `microduck@<duck-ip>`, default password `microduck`).

### 3. Install `live-duck` on the persistent partition

```bash
ssh microduck@<duck-ip>

# Store everything on the 49 GB persistent partition (survives A/B OS updates)
sudo mkdir -p /var/lib/robot/live-duck/{app,bin,data,uv-cache,uv-python}
sudo chown -R microduck:microduck /var/lib/robot/live-duck
ln -sfn /var/lib/robot/live-duck/data ~/.live-duck

# Save your Gemini API key (auto-loaded by live-duck)
echo 'GEMINI_API_KEY=your-key-here' > ~/.live-duck/.env
chmod 600 ~/.live-duck/.env

# Install uv + Python 3.12 + live-duck
export UV_INSTALL_DIR=/var/lib/robot/live-duck/bin
export UV_CACHE_DIR=/var/lib/robot/live-duck/uv-cache
export UV_PYTHON_INSTALL_DIR=/var/lib/robot/live-duck/uv-python
curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh

git clone https://github.com/SaschaHeyer/live-duck.git /var/lib/robot/live-duck/app
cd /var/lib/robot/live-duck/app
"$UV_INSTALL_DIR/uv" venv --python 3.12 .venv
"$UV_INSTALL_DIR/uv" pip install --python .venv/bin/python -e .
sudo ln -sfn /var/lib/robot/live-duck/app/.venv/bin/live-duck /usr/bin/live-duck
```

*(Optional: copy `~/.live-duck/speakers.json` from your laptop via `scp` so the duck already knows your family & teammates' voices.)*

### 4. Enable the Pro Controller `Y`-button systemd service

```bash
sudo tee /etc/systemd/system/live-duck-pad.service >/dev/null <<'EOF'
[Unit]
Description=Microduck Live Voice Mode Gamepad Toggle (Y button)
After=network-online.target padd.service robotd.service
Wants=network-online.target padd.service

[Service]
Type=simple
User=microduck
Group=microduck
SupplementaryGroups=robot audio input
Environment=HOME=/home/microduck
Environment=PYTHONUNBUFFERED=1
WorkingDirectory=/home/microduck
ExecStart=/var/lib/robot/live-duck/app/.venv/bin/live-duck pad-toggle --button-code 0x132
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now live-duck-pad.service
```

Now whenever you boot your duck and pair your Pro Controller:
- Press **`+` (Start)** → stand the duck up
- Press **`Y`** → **magenta face LED + `curious` head perk + `greet` chirp** → talk!
- Press **`Y` again** → **LED off + `coo` chirp** → Live Mode off (zero API cost)

---

## CLI Reference

| Command / Flag | Default | Description |
| :--- | :--- | :--- |
| `live-duck` | — | Run interactive Gemini Live voice session |
| `live-duck pad-toggle` | `--button-code 0x132` | Run the Pro Controller button toggle daemon |
| `live-duck ui` | `127.0.0.1:8765` | Launch the local Voice ID Studio web UI |
| `live-duck enroll <name>` | `--duration 6` | Enroll a speaker voiceprint from the microphone |
| `live-duck speakers [--remove NAME]` | — | List or remove enrolled speakers |
| `live-duck memories [--clear]` | — | Inspect or clear saved memories |
| `--model` | `gemini-3.1-flash-live-preview` | Gemini Live model ID (or `GEMINI_MODEL` env) |
| `--voice` | `Puck` | Prebuilt Gemini voice (`Puck`, `Charon`, `Kore`, `Fenrir`, `Aoede`) |
| `--speaker-threshold` | `0.72` | Cosine similarity threshold for Voice ID |
| `--video-fps` | `1.0` | Continuous eye-camera vision FPS (`0` disables continuous video) |
| `--eye-contact` / `--no-eye-contact` | `--eye-contact` | Auto-enable native 8 Hz NPU person eye-contact & following during Live Mode (falls back gracefully on older firmware) |
| `--half-duplex` / `--no-half-duplex` | `--half-duplex` | Mute mic while duck speaks to prevent echo |
| `--list-devices` | — | Print available PortAudio or ALSA devices |

---

## How the Repo Visuals & Animations Were Built

Every illustration and animation in this repo (and the LinkedIn reel in [`social/live-duck-linkedin.mp4`](social/live-duck-linkedin.mp4)) was generated with **Gemini Nano Banana 3** (`gemini-nano-banana-3`) using **true native 32-bit RGBA transparency** (`background: "transparent"` via the Interactions API — zero chroma-keying, zero `rembg`, zero AI video morphing), following the sprite-sheet workflow documented on [saschaheyer.com/log](https://saschaheyer.com/log):

- **Pollen-Style Illustrated 3×3 Sit-Down Sprite Sheet** ([Creating Website Assets with Nano Banana 3](https://saschaheyer.com/log/creating-website-assets-with-nano-banana-3) & [Log 09: Giving My Microduck a Gemini Live Voice](https://saschaheyer.com/log/giving-my-microduck-a-gemini-live-voice)): One 2K call with `background: "transparent"` produces 9 consistent comic-ink cel-shaded frames (Frames 1–3 standing & talking, Frames 4–6 crouching into a sit, Frames 7–9 seated & chirping) with `73%` true transparent pixels and antialiased alpha edges.
- **Floor-Locked Normalization & Export:** Each cell is cropped, normalized to a common foot/seat baseline (`assets/microduck-sit-sheet.webp`, `176 KB` 8-bit RGBA WebP, plus individual cells in `assets/sprites/01.webp`–`09.webp`), exported as a `123 KB` transparent mascot GIF (`assets/microduck-talk.gif`), and composited onto a clean cool-gray ESD workbench for `assets/hero-sit-demo.gif` (`398 KB`) and the 1080×1080 LinkedIn MP4 (`social/live-duck-linkedin.mp4`, `370 KB`).

<details>
<summary>🔍 Inspect the Full 3×3 Native-RGBA Illustrated Sprite Sheet</summary>
<br />
<p align="center">
  <img src="assets/microduck-sit-sheet.webp" alt="3x3 native RGBA illustrated Microduck sit-down sprite sheet generated with Nano Banana 3" width="540" />
</p>
</details>

---

## License

MIT — built for the open-source [Pollen Robotics Microduck](https://github.com/pollen-robotics/microduck) community.

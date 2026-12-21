# LinkedIn Post Draft — `live-duck`

I gave my 25 cm Pollen Robotics Microduck a real-time Gemini Live voice, offline Voice ID, persistent memory, and a one-button Pro Controller toggle — running natively on the duck's RK3566 Linux board.

Press **Y** on the controller:
→ Its face LED turns **magenta**
→ It perks its head up (`curious`) and chirps a greeting
→ Now we talk in real time (English or German)

Say *"Hey duck, sit down!"* → it sits down.
Say *"Turn your light blue!"* → its face RGB LED turns blue.
Ask *"Who is talking?"* → local pure-NumPy MFCC Voice ID recognizes me (`Sascha`, score `0.82`) and pulls my memories from disk — zero PyTorch, zero cloud backend.
Press **Y** again → LED turns off, soft duck coo, zero API tokens burned while idle.

### What actually took real hardware debugging today
Shipping Microduck OS is a minimal Yocto image — no Python, no `libportaudio`, exclusive ALSA speaker lock, and a super quiet PDM face-mic (-69 dBFS idle):

1. **Zero-PortAudio ALSA backend:** streams raw 16 kHz `arecord` + 24 kHz `aplay` with automatic `EBUSY` retry so `robotctl quack` and Gemini's voice never collide.
2. **16× soft-limiting mic preamp (`tanh(16 · (x − x̄))`):** lifts distant conversational speech to -23 dBFS without hard clipping when you lean in.
3. **Instant 0.3 s controller toggle:** subscribes directly to `padd`'s read-only Unix tap (`/run/padd/pad.sock`) and keeps `google-genai` preloaded in-process inside a `systemd` service.

*(Bonus: the 60 fps animations attached here were built straight from a single official Microduck reference photo using my Nano Banana 3 native-RGBA 2.5D parallax & 3×3 transparent sprite pipelines — zero AI video morphing, `MAE = 2.0 / 255` across all 4 depth layers.)*

Full open-source code + Microduck setup guide:
👉 https://github.com/SaschaHeyer/live-duck

---

### Ready-to-upload LinkedIn media in `social/`
- **`social/live-duck-parallax-linkedin.mp4`** — 1080×1350 (4:5 LinkedIn portrait), 60 fps, 2.5 MB, 6s seamless loop (4-layer Nano Banana 3 native-RGBA 2.5D parallax reel)
- **`social/live-duck-sprite-showcase.mp4`** — 1080×1080 (1:1 LinkedIn square), 60 fps, ~1.1 MB, 8s seamless loop (3×3 native-RGBA transparent Microduck sprite + live acoustic waveform + tool-call cards)

# LinkedIn Post Draft: `live-duck`

I gave my 25 cm Pollen Robotics Microduck a real-time Gemini Live voice, offline Voice ID, persistent memory, and a one-button Pro Controller toggle, all running natively on the duck's RK3566 Linux board.

Press **Y** on the controller:
➡️ Its face LED turns **magenta**
➡️ It perks its head up (`curious`) and chirps a greeting
➡️ Now we talk in real time (English or German)

Say *"Hey duck, sit down!"* and it physically sits down.
Say *"Turn your light blue!"* and its face RGB LED turns blue.
Ask *"Who is talking?"* and local pure-NumPy MFCC Voice ID recognizes me (`Sascha`, score `0.82`) and pulls my memories from disk, with zero PyTorch and zero cloud backend.
Press **Y** again and the LED turns off with a soft duck coo, burning zero API tokens while idle.

### What actually took real hardware debugging

Shipping Microduck OS is a minimal aarch64 Yocto image with no Python, no `libportaudio`, an exclusive ALSA speaker lock, and a super quiet PDM face-mic (-69 dBFS idle):

➡️ **Zero-PortAudio ALSA backend:** streams raw 16 kHz `arecord` + 24 kHz `aplay` with an 8x `EBUSY` retry loop so `robotctl quack` and Gemini's voice never collide.
➡️ **16x soft-limiting mic preamp (`tanh(16 * (x - mean(x)))`):** lifts distant conversational speech without hard clipping when you lean in, plus drops the first 250 ms startup pop.
➡️ **Instant 0.3 s controller toggle:** subscribes directly to `padd`'s read-only Unix tap (`/run/padd/pad.sock`) and keeps `google-genai` preloaded in-process inside a `systemd` service.

*(And yes, the illustrated Microduck animation attached here was generated in one 2K call with Gemini Nano Banana 3's true native RGBA transparency, normalized to a floor-locked 3x3 WebP sprite sheet, and rendered onto a clean ESD workbench with zero AI video morphing.)*

Full write-up + interactive sprite demo:
https://saschaheyer.com/log/giving-my-microduck-a-gemini-live-voice

Open-source repo + Microduck setup guide:
https://github.com/SaschaHeyer/live-duck

What is the first physical tool you would wire up to a desk robot with Gemini Live?

#GeminiLive #Robotics #Microduck #OpenSource #NanoBanana

---

### Ready-to-upload media in `social/`
- **`social/live-duck-linkedin.mp4`** (1080x1080 square, 370 KB, illustrated Pollen-style Microduck actually sitting down on *"Hey duck, sit down!"* on a clean cool-gray ESD workbench)

"""Pollen Robotics Microduck-styled local Web UI for Voice ID enrollment & live testing."""

from __future__ import annotations

import json
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .speaker import DEFAULT_SPEAKERS_PATH, SpeakerStore

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Microduck Voice ID Studio — Pollen Robotics Style</title>
<style>
  :root {
    --bg: #FAF7F0;
    --card: #FFFFFF;
    --ink: #181B20;
    --muted: #666B75;
    --duck-yellow: #FFD23F;
    --duck-yellow-deep: #F2B705;
    --beak-orange: #FF6B35;
    --mint: #16A34A;
    --mint-soft: #DCFCE7;
    --border: #E8E2D5;
    --shadow: 0 10px 30px rgba(24, 27, 32, 0.06);
    --radius: 22px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    min-height: 100vh;
    padding: 28px 20px 60px;
  }
  .wrap { max-width: 980px; margin: 0 auto; }

  /* Header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    margin-bottom: 28px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 16px; }
  .duck-badge {
    width: 68px; height: 68px;
    background: var(--duck-yellow);
    border-radius: 20px;
    display: grid; place-items: center;
    box-shadow: 0 8px 20px rgba(242, 183, 5, 0.35);
    border: 2px solid var(--ink);
    transition: transform 0.25s ease;
  }
  .duck-badge.listening { animation: bob 0.9s infinite ease-in-out; }
  .duck-badge.matched { background: #A7F3D0; transform: scale(1.06); }
  @keyframes bob {
    0%, 100% { transform: translateY(0) rotate(0deg); }
    50% { transform: translateY(-5px) rotate(-3deg); }
  }
  h1 { margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }
  .subtitle { margin: 3px 0 0; color: var(--muted); font-size: 0.95rem; }
  .pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 8px 14px; border-radius: 999px;
    background: var(--card); border: 1.5px solid var(--border);
    font-size: 0.85rem; font-weight: 600;
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--mint); }

  /* Layout */
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 22px;
  }
  .card {
    background: var(--card);
    border: 1.5px solid var(--border);
    border-radius: var(--radius);
    padding: 24px;
    box-shadow: var(--shadow);
  }
  .card h2 {
    margin: 0 0 6px;
    font-size: 1.15rem;
    display: flex; align-items: center; gap: 8px;
  }
  .card p.desc { margin: 0 0 18px; color: var(--muted); font-size: 0.9rem; line-height: 1.45; }

  /* Inputs & Buttons */
  label { display: block; font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 6px; }
  input[type="text"] {
    width: 100%; padding: 12px 14px;
    border-radius: 14px; border: 1.5px solid var(--border);
    font-size: 1rem; outline: none; background: #FFFDF9;
    transition: border-color 0.15s;
  }
  input[type="text"]:focus { border-color: var(--ink); }

  .btn-row { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
  button {
    border: 2px solid var(--ink);
    border-radius: 999px;
    padding: 11px 20px;
    font-size: 0.95rem;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.12s ease, box-shadow 0.12s ease, background 0.15s;
    display: inline-flex; align-items: center; gap: 8px;
  }
  button:active { transform: translateY(1px); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-primary {
    background: var(--duck-yellow); color: var(--ink);
    box-shadow: 0 4px 0 var(--ink);
  }
  .btn-primary:hover:not(:disabled) { background: var(--duck-yellow-deep); }
  .btn-accent {
    background: var(--beak-orange); color: #fff;
    box-shadow: 0 4px 0 var(--ink);
  }
  .btn-ghost {
    background: #fff; color: var(--ink);
    border: 1.5px solid var(--border);
    padding: 7px 13px; font-size: 0.82rem;
  }
  .btn-ghost:hover { border-color: var(--ink); }

  /* Waveform */
  canvas.wave {
    width: 100%; height: 68px;
    background: #FFFDF7;
    border: 1.5px solid var(--border);
    border-radius: 14px;
    margin-top: 16px;
    display: block;
  }
  .status-line {
    margin-top: 10px; font-size: 0.88rem; color: var(--muted);
    min-height: 1.3em; font-weight: 500;
  }
  .status-line.ok { color: var(--mint); font-weight: 700; }
  .status-line.err { color: #DC2626; font-weight: 700; }

  /* Live Recognition Result */
  .id-box {
    margin-top: 16px;
    padding: 18px;
    border-radius: 16px;
    background: #FFFDF7;
    border: 1.5px solid var(--border);
    text-align: center;
  }
  .id-box.matched { background: var(--mint-soft); border-color: var(--mint); }
  .id-name { font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; }
  .id-conf { font-size: 0.88rem; color: var(--muted); margin-top: 4px; }

  .score-list { margin-top: 14px; display: flex; flex-direction: column; gap: 8px; }
  .score-row { display: grid; grid-template-columns: 92px 1fr 48px; align-items: center; gap: 10px; font-size: 0.88rem; }
  .bar-bg { height: 10px; background: #EFECE3; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--duck-yellow-deep); border-radius: 999px; transition: width 0.2s ease; }
  .bar-fill.top { background: var(--mint); }

  /* Enrolled Voices Table */
  .full-card { margin-top: 22px; }
  .voice-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px; margin-top: 12px; }
  .voice-chip {
    display: flex; align-items: center; justify-content: space-between;
    padding: 13px 15px; border-radius: 16px;
    background: #FFFDF7; border: 1.5px solid var(--border);
  }
  .voice-meta strong { display: block; font-size: 1rem; }
  .voice-meta span { font-size: 0.8rem; color: var(--muted); }
  .threshold-row {
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; margin-top: 14px; font-size: 0.86rem; color: var(--muted);
  }
  .threshold-row input { flex: 1; accent-color: var(--beak-orange); }
  .empty { color: var(--muted); font-size: 0.92rem; padding: 12px 0; }

    .prompt-box {
      margin-top: 12px;
      padding: 12px 14px;
      border-radius: 14px;
      background: #fffbeb;
      border: 1.5px dashed #f59e0b;
    }
    .prompt-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #b45309;
    }
    .prompt-next {
      background: #fef3c7;
      border: 1px solid #fcd34d;
      color: #92400e;
      font-size: 11px;
      font-weight: 700;
      padding: 3px 9px;
      border-radius: 999px;
      cursor: pointer;
    }
    .prompt-next:hover { background: #fde68a; }
    .prompt-text {
      margin: 0;
      font-size: 14px;
      line-height: 1.45;
      color: #1f2937;
      font-style: italic;
    }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="duck-badge" id="duckBadge" title="Microduck">
        <!-- Cute Pollen Robotics Microduck SVG -->
        <svg width="46" height="46" viewBox="0 0 64 64" fill="none">
          <rect x="14" y="16" width="36" height="34" rx="16" fill="#FFFFFF" stroke="#181B20" stroke-width="3"/>
          <circle cx="25" cy="30" r="3.8" fill="#181B20"/>
          <circle cx="39" cy="30" r="3.8" fill="#181B20"/>
          <circle cx="26.2" cy="28.8" r="1.2" fill="#FFFFFF"/>
          <circle cx="40.2" cy="28.8" r="1.2" fill="#FFFFFF"/>
          <path d="M25 38 C25 35, 39 35, 39 38 C39 42.5, 25 42.5, 25 38 Z" fill="#FF6B35" stroke="#181B20" stroke-width="2.5"/>
          <path d="M27 16 L31 8 L35 16" stroke="#181B20" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </div>
      <div>
        <h1>Microduck Voice ID Studio</h1>
        <p class="subtitle">Train &amp; test local speaker recognition for your Pollen Robotics Microduck</p>
      </div>
    </div>
    <div class="pill"><span class="dot"></span> Local MacBook / Pi Mic &bull; 16 kHz MFCC</div>
  </header>

  <div class="grid">
    <!-- Card 1: Enroll -->
    <section class="card">
      <h2>1. Train a Voice ID</h2>
      <p class="desc">Enter a name and speak naturally for 5 seconds. Record 2&ndash;3 samples per person for rock-solid recognition.</p>
      <label for="speakerName">Speaker Name</label>
      <input id="speakerName" type="text" placeholder="e.g. Sascha" autocomplete="off" />
      <div class="prompt-box">
        <div class="prompt-head">
          <span>Read aloud while recording</span>
          <button id="nextPromptBtn" type="button" class="prompt-next">Next prompt &#x21bb;</button>
        </div>
        <p id="samplePrompt" class="prompt-text"></p>
      </div>
      <div class="btn-row">
        <button id="enrollBtn" class="btn-primary">Record 5s Sample</button>
      </div>
      <canvas id="enrollWave" class="wave" width="420" height="68"></canvas>
      <div id="enrollStatus" class="status-line">Ready to record a voice sample.</div>
    </section>

    <!-- Card 2: Live Test -->
    <section class="card">
      <h2>2. Live Voice ID Test</h2>
      <p class="desc">Speak into your MacBook mic to see who Microduck thinks is talking in real time.</p>
      <div class="btn-row" style="margin-top:0;">
        <button id="testBtn" class="btn-accent">Start Live Test</button>
      </div>
      <div class="threshold-row">
        <span>Match threshold</span>
        <input id="thresholdSlider" type="range" min="0.55" max="0.95" step="0.01" value="0.72" />
        <strong id="thresholdVal">0.72</strong>
      </div>
      <div id="idBox" class="id-box">
        <div id="idName" class="id-name">Waiting...</div>
        <div id="idConf" class="id-conf">Click "Start Live Test" and talk</div>
      </div>
      <div id="scoreList" class="score-list"></div>
    </section>
  </div>

  <!-- Card 3: Enrolled Voices -->
  <section class="card full-card">
    <h2>Enrolled Voices</h2>
    <p class="desc">Saved locally in <code>~/.live-duck/speakers.json</code> and automatically used by <code>live-duck</code> during Gemini Live sessions.</p>
    <div id="voiceList" class="voice-list"></div>
  </section>
</div>

<script>
    const SAMPLE_PROMPTS = [
      "\"Hey Microduck! I am training my voice so you always recognize me when we chat.\"",
      "\"Good morning little duck — let's waddle around the desk and see what's on the agenda today.\"",
      "\"The quick yellow duck jumped joyfully over five cozy pillows and gave a happy chirp.\"",
      "\"Can you remember my favorite coffee order, check the weather, and tell me a quick joke?\"",
      "\"Testing one, two, three — speaking naturally in my normal voice from start to finish.\""
    ];
    let promptIdx = 0;
    const samplePromptEl = document.getElementById("samplePrompt");
    function renderPrompt() {
      if (samplePromptEl) samplePromptEl.textContent = SAMPLE_PROMPTS[promptIdx];
    }
    function nextPrompt() {
      promptIdx = (promptIdx + 1) % SAMPLE_PROMPTS.length;
      renderPrompt();
    }
    document.getElementById("nextPromptBtn").addEventListener("click", nextPrompt);
    renderPrompt();

const TARGET_SR = 16000;
let liveTesting = false;
let liveStream = null;
let liveCtx = null;
let liveProcessor = null;
let liveBuffer = [];

const duckBadge = document.getElementById("duckBadge");
const enrollBtn = document.getElementById("enrollBtn");
const speakerInput = document.getElementById("speakerName");
const enrollStatus = document.getElementById("enrollStatus");
const enrollWave = document.getElementById("enrollWave");
const testBtn = document.getElementById("testBtn");
const idBox = document.getElementById("idBox");
const idName = document.getElementById("idName");
const idConf = document.getElementById("idConf");
const scoreList = document.getElementById("scoreList");
const voiceList = document.getElementById("voiceList");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdVal = document.getElementById("thresholdVal");

thresholdSlider.addEventListener("input", () => {
  thresholdVal.textContent = Number(thresholdSlider.value).toFixed(2);
});

function downsampleTo16kInt16(float32, inputRate) {
  const ratio = inputRate / TARGET_SR;
  const outLen = Math.floor(float32.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    const count = Math.max(1, end - start);
    for (let j = start; j < end; j++) sum += float32[j];
    const s = Math.max(-1, Math.min(1, sum / count));
    pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return pcm;
}

function drawWave(canvas, samples) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#FF6B35";
  ctx.lineWidth = 2;
  ctx.beginPath();
  const step = Math.max(1, Math.floor(samples.length / w));
  for (let x = 0; x < w; x++) {
    const v = samples[x * step] || 0;
    const y = (0.5 - v * 0.45) * h;
    if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

async function refreshSpeakers() {
  const res = await fetch("/api/speakers");
  const data = await res.json();
  const list = data.speakers || [];
  if (!list.length) {
    voiceList.innerHTML = '<div class="empty">No voices enrolled yet. Record your first sample above!</div>';
    return;
  }
  voiceList.innerHTML = list.map(s => `
    <div class="voice-chip">
      <div class="voice-meta">
        <strong>${escapeHtml(s.name)}</strong>
        <span>${s.samples} sample${s.samples === 1 ? "" : "s"}</span>
      </div>
      <div style="display:flex; gap:6px;">
        <button class="btn-ghost" onclick="prefill('${escapeJs(s.name)}')">+ Sample</button>
        <button class="btn-ghost" onclick="deleteSpeaker('${escapeJs(s.name)}')">Remove</button>
      </div>
    </div>
  `).join("");
}

function prefill(name) {
  speakerInput.value = name;
  speakerInput.focus();
}

async function deleteSpeaker(name) {
  await fetch("/api/speakers?name=" + encodeURIComponent(name), { method: "DELETE" });
  refreshSpeakers();
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function escapeJs(s) {
  return s.replace(/\\/g, "\\\\").replace(/'/g, "\\'");
}

enrollBtn.addEventListener("click", async () => {
  const name = speakerInput.value.trim();
  if (!name) {
    enrollStatus.textContent = "Please enter a speaker name first.";
    enrollStatus.className = "status-line err";
    speakerInput.focus();
    return;
  }
  if (liveTesting) stopLiveTest();

  enrollBtn.disabled = true;
  duckBadge.classList.add("listening");
  enrollStatus.className = "status-line";
  enrollStatus.textContent = "Requesting microphone...";

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(stream);
    const proc = audioCtx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    const durationMs = 5000;
    const start = Date.now();

    proc.onaudioprocess = (e) => {
      const ch = e.inputBuffer.getChannelData(0);
      chunks.push(new Float32Array(ch));
      drawWave(enrollWave, ch);
      const left = Math.max(0, ((durationMs - (Date.now() - start)) / 1000)).toFixed(1);
      enrollStatus.textContent = `Recording "${name}"... speak naturally (${left}s left)`;
    };

    src.connect(proc);
    proc.connect(audioCtx.destination);

    await new Promise(r => setTimeout(r, durationMs));

    proc.disconnect();
    src.disconnect();
    stream.getTracks().forEach(t => t.stop());
    const sr = audioCtx.sampleRate;
    await audioCtx.close();

    // Merge float32 chunks & downsample to 16kHz Int16
    const total = chunks.reduce((a, c) => a + c.length, 0);
    const merged = new Float32Array(total);
    let offset = 0;
    for (const c of chunks) { merged.set(c, offset); offset += c.length; }
    const pcm = downsampleTo16kInt16(merged, sr);

    enrollStatus.textContent = "Extracting voiceprint...";
    const res = await fetch("/api/enroll?name=" + encodeURIComponent(name), {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: pcm.buffer,
    });
    const out = await res.json();
    if (out.ok) {
      enrollStatus.textContent = `Saved voiceprint for "${name}"! (Record another sample to make it even stronger.)`;
      enrollStatus.className = "status-line ok";
      nextPrompt();
      await refreshSpeakers();
    } else {
      enrollStatus.textContent = out.error || "Too quiet — try speaking a bit louder.";
      enrollStatus.className = "status-line err";
    }
  } catch (err) {
    enrollStatus.textContent = "Mic error: " + err.message;
    enrollStatus.className = "status-line err";
  } finally {
    duckBadge.classList.remove("listening");
    enrollBtn.disabled = false;
  }
});

async function startLiveTest() {
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    liveCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = liveCtx.createMediaStreamSource(liveStream);
    liveProcessor = liveCtx.createScriptProcessor(4096, 1, 1);
    liveBuffer = [];
    const sr = liveCtx.sampleRate;
    await liveCtx.resume();
    const neededSamples = Math.floor(sr * 2.0);

    liveProcessor.onaudioprocess = async (e) => {
      if (!liveTesting) return;
      const ch = new Float32Array(e.inputBuffer.getChannelData(0));
      liveBuffer.push(ch);
      const total = liveBuffer.reduce((a, c) => a + c.length, 0);
      if (total >= neededSamples) {
        const merged = new Float32Array(total);
        let off = 0;
        for (const c of liveBuffer) { merged.set(c, off); off += c.length; }
        liveBuffer = [];
        const pcm = downsampleTo16kInt16(merged, sr);
        const thr = thresholdSlider.value;
        try {
          const res = await fetch(`/api/identify?threshold=${thr}`, {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body: pcm.buffer,
          });
          const data = await res.json();
          renderIdentifyResult(data);
        } catch (_) {}
      }
    };

    src.connect(liveProcessor);
    liveProcessor.connect(liveCtx.destination);
    liveTesting = true;
    testBtn.textContent = "Stop Live Test";
    duckBadge.classList.add("listening");
    idName.textContent = "Listening...";
    idConf.textContent = "Speak naturally into your mic";
  } catch (err) {
    idName.textContent = "Mic Error";
    idConf.textContent = err.message;
  }
}

function stopLiveTest() {
  liveTesting = false;
  if (liveProcessor) { liveProcessor.disconnect(); liveProcessor = null; }
  if (liveStream) { liveStream.getTracks().forEach(t => t.stop()); liveStream = null; }
  if (liveCtx) { liveCtx.close(); liveCtx = null; }
  testBtn.textContent = "Start Live Test";
  duckBadge.classList.remove("listening", "matched");
}

function renderIdentifyResult(data) {
  if (!data.speech_detected) {
    idBox.classList.remove("matched");
    duckBadge.classList.remove("matched");
    idName.textContent = "Listening...";
    idConf.textContent = "No speech detected";
  } else if (data.matched) {
    idBox.classList.add("matched");
    duckBadge.classList.add("matched");
    idName.textContent = `Quack! Hi, ${data.matched}!`;
    idConf.textContent = `Confidence ${(data.score * 100).toFixed(1)}%`;
  } else {
    idBox.classList.remove("matched");
    duckBadge.classList.remove("matched");
    idName.textContent = "Unknown Speaker";
    idConf.textContent = `Best score ${(data.score * 100).toFixed(1)}% (below threshold)`;
  }

  const scores = data.scores || [];
  scoreList.innerHTML = scores.map((s, idx) => `
    <div class="score-row">
      <strong>${escapeHtml(s.name)}</strong>
      <div class="bar-bg"><div class="bar-fill ${idx === 0 && data.matched ? "top" : ""}" style="width:${Math.round(s.score * 100)}%"></div></div>
      <span>${Math.round(s.score * 100)}%</span>
    </div>
  `).join("");
}

testBtn.addEventListener("click", () => {
  if (liveTesting) stopLiveTest(); else startLiveTest();
});

refreshSpeakers();
</script>
</body>
</html>
"""


def make_handler(store: SpeakerStore) -> type[BaseHTTPRequestHandler]:
    class VoiceIDHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/speakers":
                store.load()
                self._send_json({"speakers": store.list_profiles()})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0"))
            pcm = self.rfile.read(length)

            if parsed.path == "/api/enroll":
                name = (qs.get("name", [""])[0]).strip()
                if not name:
                    self._send_json({"ok": False, "error": "Missing speaker name"}, HTTPStatus.BAD_REQUEST)
                    return
                ok = store.enroll(name, pcm)
                if ok:
                    self._send_json({"ok": True, "speakers": store.list_profiles()})
                else:
                    self._send_json(
                        {"ok": False, "error": "Not enough speech detected. Speak a bit louder and try again."}
                    )
                return

            if parsed.path == "/api/identify":
                try:
                    threshold = float(qs.get("threshold", ["0.72"])[0])
                except ValueError:
                    threshold = 0.72
                result = store.score_all(pcm, threshold=threshold)
                self._send_json(result)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/api/speakers":
                name = (qs.get("name", [""])[0]).strip()
                removed = store.remove(name) if name else False
                self._send_json({"ok": removed, "speakers": store.list_profiles()})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            # Keep terminal output clean
            return

    return VoiceIDHandler


def run_voice_id_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    speakers_path: Path | str = DEFAULT_SPEAKERS_PATH,
    open_browser: bool = True,
) -> None:
    """Start the local Microduck Voice ID Studio web server."""
    store = SpeakerStore(path=speakers_path)
    server = ThreadingHTTPServer((host, port), make_handler(store))
    url = f"http://{host}:{port}"
    print(f"[live-duck] Microduck Voice ID Studio running at {url}")
    print("[live-duck] Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[live-duck] Voice ID Studio stopped.")
    finally:
        server.server_close()

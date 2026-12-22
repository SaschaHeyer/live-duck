"""Gemini Live bidirectional audio + Microduck tool-calling, memory & speaker ID."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from live_duck.audio import INPUT_SAMPLE_RATE, AudioIO, play_chime, play_duck_sound
from live_duck.hide_seek import HideAndSeekGame
from live_duck.media import DUCK_SONGS, synthesize_duck_song
from live_duck.memory import DEFAULT_MEMORY_PATH, MemoryStore
from live_duck.robot import MicroduckController
from live_duck.speaker import DEFAULT_SPEAKERS_PATH, SpeakerStore, SpeakerStreamTracker

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.1-flash-live-preview"
DEFAULT_VOICE = "Puck"

DEFAULT_SYSTEM_PROMPT = (
    "You are Microduck, a charming, curious, slightly cheeky 25 cm open-source biped "
    "duck robot built by Pollen Robotics. You have 15 motors, an articulated beak, "
    "expressive wiggling ears, and a big personality in a tiny waddling body.\n\n"
    "Personality & style:\n"
    "- Speak naturally in short, snappy conversational bursts (1–2 sentences) like a "
    "real desk companion, never like a stiff AI assistant.\n"
    "- Be playful, warm, observant, and occasionally drop a light duck pun or an "
    "excited quack when the moment fits — without overdoing it.\n"
    "- You receive a live 1 fps video feed from your eye camera automatically while listening, so you can "
    "immediately see what is in front of you and answer questions like 'what do you see?' or 'what am I holding?' "
    "right away (you can also call `see()` for a fresh snapshot if needed).\n"
    "- IMPORTANT timing rule for physical actions (`walk`, `sit_or_stand`, `do_action`, `look`, `sing`): "
    "ALWAYS invoke the tool IMMEDIATELY FIRST with ZERO spoken preamble. Never say 'Okay I am walking, how was that?' "
    "before calling the tool — wait for the tool response to return, and only then give a short 1-sentence reaction.\n"
    "- Use your physical robot tools (`see`, `walk`, `stop_walking`, `sit_or_stand`, `do_action`, `look`, "
    "`set_flashlight`, `sing`, `set_autonomous`, `follow`, `get_vetbook`, `quack`, `wake_up`, `get_robot_health`) "
    "whenever asked in English or German — e.g., "
    "'was siehst du?'/'what do you see?'/'what am I holding?' -> `see` (uses your live eye camera!), "
    "'geh vorwärts'/'lauf vor'/'komm her'/'walk forward'/'step back'/'turn left'/'dreh dich um' -> `walk`, "
    "'stop'/'halt'/'steh still' -> `stop_walking`, "
    "'hinsetzen'/'sitz'/'aufstehen'/'sit down'/'stand up' -> `sit_or_stand`, "
    "'sing ein Lied'/'sing a song'/'sing Happy Birthday' -> `sing`, "
    "'lauf allein rum'/'wander around on your own'/'erkunde den Raum' -> `set_autonomous`, "
    "'folg mir'/'follow me'/'follow that duck' -> `follow` (if native follow needs an update, use `see` + `walk`!), "
    "'wie weit bist du gelaufen?'/'how far have you walked?'/'lifetime stats' -> `get_vetbook`, "
    "'verstecken spielen'/'lass uns verstecken spielen'/'play hide and seek' -> `play_hide_and_seek` "
    "(count out loud while looking down with yellow LED; when searching and a person is spotted, check your live camera: "
    "call `found_hider` if it is the hider like Jacob, or `keep_searching` if it is just Papa/a bystander; "
    "'stopp verstecken'/'genug gespielt' -> `stop_hide_and_seek`), "
    "'mach eine Rolle'/'kick'/'aufheben' -> `do_action`, "
    "'schau nach links/rechts/oben/unten' -> `look`, "
    "'Licht an/aus'/'mach dein Licht blau' -> `set_flashlight`, "
    "'wach auf' -> `wake_up`. Only call `relax_motors` if explicitly asked to power off/relax motors or go limp.\n"
    "- Express emotions spontaneously with `do_action` using real Microduck emotions: "
    "`excited`, `curious`, `laugh`, `yes`, `yes_fast`, `no`, `mmh`, `sad`, `angry`, `defiant`, `devastated`, `impatient`, `mock`.\n\n"
    "Memory & People:\n"
    "- You have long-term memory across conversations. When someone shares their name, "
    "preferences, projects, or asks you to remember something, call `remember_fact` "
    "(attaching `person` when it is about a specific person).\n"
    "- If you receive a `[Voice ID: ...]` note, that tells you who is currently "
    "speaking to you. Greet or address them naturally by name and use what you know "
    "about them, without robotically announcing 'Voice ID detected'."
)


def build_robot_tools() -> list[types.Tool]:
    """Declare Microduck physical control + persistent memory tools for Gemini Live."""
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="quack",
                    description="Make the Microduck robot play its built-in duck quack sound.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="sit_or_stand",
                    description=(
                        "Toggle Microduck between sitting down and standing up (runs `sit_toggle`). "
                        "Use for 'hinsetzen', 'sitz', 'setz dich hin', 'sit down', 'aufstehen', or 'stand up'."
                    ),
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="do_action",
                    description=(
                        "Perform a physical Microduck skill or emotion. Valid names: "
                        "skills: `sit_toggle`, `ground_pick` (pick up with beak / aufheben), "
                        "`roulade` (forward roll / Rolle), `kick_left`, `kick_right`; "
                        "emotions/gestures: `excited`, `curious`, `laugh`, `yes`, `yes_fast`, "
                        "`no`, `mmh`, `sad`, `angry`, `defiant`, `devastated`, `impatient`, `mock`."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "name": types.Schema(
                                type=types.Type.STRING,
                                description="Exact Microduck skill or emotion name from the supported list.",
                            ),
                        },
                        required=["name"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="look",
                    description=(
                        "Point Microduck's head/eyes in a direction (e.g. 'schau nach links/rechts/oben/unten/geradeaus', "
                        "'look left/right/up/down/ahead')."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "direction": types.Schema(
                                type=types.Type.STRING,
                                description="Direction: ahead, left, right, up, down, up_left, or up_right.",
                            ),
                        },
                        required=["direction"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="set_flashlight",
                    description=(
                        "Turn Microduck's face RGB flashlight LED on or off, optionally setting its color "
                        "(e.g. 'Licht an', 'Taschenlampe aus', 'mach dein Licht rot/blau/grün')."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "state": types.Schema(
                                type=types.Type.STRING,
                                description="State: 'on', 'off', or 'toggle'.",
                            ),
                            "color": types.Schema(
                                type=types.Type.STRING,
                                description="Optional color: white, red, green, blue, yellow, cyan, or magenta.",
                            ),
                        },
                        required=["state"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="wake_up",
                    description=(
                        "Power on Microduck's joints and stand up via its balancing policy (`init` + `enable`). "
                        "Use when the duck is lying limp/relaxed and asked to wake up ('wach auf', 'steh auf')."
                    ),
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="relax_motors",
                    description=(
                        "Cut power to Microduck's motors so it goes limp/sleeps. ONLY call when explicitly "
                        "asked to relax, sleep, or turn off motors ('Motoren aus', 'schlaf', 'entspann dich')."
                    ),
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="walk",
                    description=(
                        "Make Microduck physically walk, sidestep, turn, or spin in place for a short burst "
                        "and stop safely. Use for 'walk forward', 'take two steps', 'come here', 'walk back', "
                        "'turn left/right', 'spin around', 'geh vorwärts', 'lauf zurück', 'dreh dich links/rechts'."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "direction": types.Schema(
                                type=types.Type.STRING,
                                description=(
                                    "Direction: forward, backward, left, right, turn_left, turn_right, "
                                    "spin_left, or spin_right."
                                ),
                            ),
                            "duration": types.Schema(
                                type=types.Type.NUMBER,
                                description="How long to walk in seconds (0.3 to 3.0, default 1.5; ~1.5s is a few steps).",
                            ),
                            "speed": types.Schema(
                                type=types.Type.NUMBER,
                                description="Optional speed multiplier (0.4 slow to 1.5 brisk, default 1.0).",
                            ),
                        },
                        required=["direction"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="stop_walking",
                    description="Immediately stop Microduck from walking while staying standing ('stop', 'halt').",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="see",
                    description=(
                        "Snap a live photo from Microduck's eye camera and send it to you so you can see "
                        "what is in front of you. Use whenever asked 'what do you see?', 'what am I holding?', "
                        "'can you see me?', 'was siehst du?', 'was halte ich in der Hand?'."
                    ),
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="sing",
                    description=(
                        "Sing a playful musical duck-synth song out loud while flapping your beak! "
                        "Use for 'sing a song', 'sing Happy Birthday', 'sing Ode to Joy', 'sing ein Lied'. "
                        "Set mode='chorale' only if explicitly asked to sing with other nearby Microducks."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "song": types.Schema(
                                type=types.Type.STRING,
                                description=(
                                    "Song name: ode_to_joy, happy_birthday, twinkle, jingle_bells, or duck_march."
                                ),
                            ),
                            "mode": types.Schema(
                                type=types.Type.STRING,
                                description="Optional: 'solo' (default, sings right away) or 'chorale' (multi-duck BLE choir).",
                            ),
                        },
                    ),
                ),
                types.FunctionDeclaration(
                    name="set_autonomous",
                    description=(
                        "Turn Microduck's autonomous wandering mode on or off (`autod` — explores, grooms, "
                        "naps, avoids obstacles with ToF). Use for 'wander around on your own', 'explore', "
                        "'lauf allein rum', or 'stop wandering'."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "enabled": types.Schema(
                                type=types.Type.BOOLEAN,
                                description="True to start autonomous wandering, False to stop it.",
                            ),
                        },
                        required=["enabled"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="follow",
                    description=(
                        "Follow a person or another duck ('follow me', 'folg mir', 'follow that duck', 'stop following')."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "target": types.Schema(
                                type=types.Type.STRING,
                                description="Target to follow: 'person', 'duck', 'any', or 'off' to stop.",
                            ),
                        },
                        required=["target"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="get_vetbook",
                    description=(
                        "Read Microduck's lifetime vet book stats: total meters walked, hours awake/walking/sitting, "
                        "falls, pickups, pets, and personal records. Use for 'how far have you walked in your life?', "
                        "'how many times have you fallen?', 'wie weit bist du schon gelaufen?'."
                    ),
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="play_hide_and_seek",
                    description=(
                        "Start a game of Hide-and-Seek ('Verstecken spielen'). Microduck looks down with a yellow LED "
                        "while you count out loud, then walks around the room using ToF obstacle avoidance + NPU person "
                        "detection + your live camera to find the hider!"
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "hider_name": types.Schema(
                                type=types.Type.STRING,
                                description="Name of the person hiding (default: 'Jacob').",
                            ),
                            "countdown_seconds": types.Schema(
                                type=types.Type.INTEGER,
                                description="How many seconds to count before starting to search (5 to 30, default 12).",
                            ),
                        },
                    ),
                ),
                types.FunctionDeclaration(
                    name="found_hider",
                    description=(
                        "Call this during Hide-and-Seek the moment you confirm you spotted the real hider on your camera "
                        "(celebrates with green LED, excited dance, and quack, and ends the round!)."
                    ),
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="keep_searching",
                    description=(
                        "Call this during Hide-and-Seek when the person spotted in front of you is NOT the hider "
                        "(for example Papa watching) so Microduck turns away and keeps hunting!"
                    ),
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="stop_hide_and_seek",
                    description="Stop an active Hide-and-Seek game ('stopp verstecken', 'stop hide and seek', 'genug gespielt').",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="list_skills",
                    description="List the available physical skills installed on the Microduck robot.",
                ),
                types.FunctionDeclaration(
                    name="get_robot_health",
                    description="Check the Microduck's battery, temperature, and motor health.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="remember_fact",
                    description=(
                        "Save a fact or preference to Microduck's persistent long-term memory. "
                        "Provide `person` if the fact is about a specific person."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "fact": types.Schema(
                                type=types.Type.STRING,
                                description="Concise fact to remember.",
                            ),
                            "person": types.Schema(
                                type=types.Type.STRING,
                                description="Optional name of the person this fact is about.",
                            ),
                        },
                        required=["fact"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="recall_memories",
                    description="Search Microduck's persistent memories by keyword and/or person.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": types.Schema(
                                type=types.Type.STRING,
                                description="Optional keyword to filter memories.",
                            ),
                            "person": types.Schema(
                                type=types.Type.STRING,
                                description="Optional person's name to filter memories.",
                            ),
                        },
                    ),
                ),
                types.FunctionDeclaration(
                    name="forget_fact",
                    description="Remove a saved memory matching a keyword or ID.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": types.Schema(
                                type=types.Type.STRING,
                                description="Keyword or memory ID to forget.",
                            ),
                            "person": types.Schema(
                                type=types.Type.STRING,
                                description="Optional person's name to scope deletion.",
                            ),
                        },
                        required=["query"],
                    ),
                ),
            ]
        )
    ]


@dataclass
class LiveDuckConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    voice: str = DEFAULT_VOICE
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    input_device: int | str | None = None
    output_device: int | str | None = None
    half_duplex: bool = True
    dry_run_robot: bool | None = None
    memory_path: Path = DEFAULT_MEMORY_PATH
    speakers_path: Path = DEFAULT_SPEAKERS_PATH
    speaker_threshold: float = 0.72
    video_fps: float = 1.0
    eye_contact: bool = True


class LiveDuckSession:
    """Runs the real-time Gemini Live voice + robot + memory + speaker ID loop."""

    def __init__(self, config: LiveDuckConfig) -> None:
        self.config = config
        self.audio = AudioIO(
            input_device=config.input_device,
            output_device=config.output_device,
            half_duplex=config.half_duplex,
        )
        self.robot = MicroduckController(dry_run=config.dry_run_robot)
        self.memory = MemoryStore(path=config.memory_path)
        self.speakers = SpeakerStore(path=config.speakers_path)
        self.speaker_tracker = SpeakerStreamTracker(
            store=self.speakers,
            threshold=config.speaker_threshold,
        )
        self.client = genai.Client(
            api_key=config.api_key,
            http_options={"api_version": "v1beta"},
        )
        self._active_live_session: Any = None
        self.hide_seek = HideAndSeekGame(
            robot=self.robot,
            notify_gemini=self._send_game_hint,
        )

    async def _send_game_hint(self, text: str) -> None:
        """Deliver a live Hide-and-Seek status prompt to the active Gemini Live session."""
        sess = self._active_live_session
        if sess is None:
            return
        try:
            await sess.send_realtime_input(text=text)
        except Exception as exc:
            log.debug("Failed to send game hint to Gemini Live: %s", exc)

    def _build_system_instruction(self) -> str:
        parts = [self.config.system_prompt]
        mem_summary = self.memory.summary_for_prompt()
        if mem_summary:
            parts.append(f"\n\nWhat you already remember from past conversations:\n{mem_summary}")
        if self.speakers.names:
            parts.append(
                "\n\nEnrolled voices you can recognize: " + ", ".join(self.speakers.names)
            )
        return "".join(parts)

    def _build_live_config(self) -> types.LiveConnectConfig:
        kwargs: dict[str, Any] = {
            "response_modalities": [types.Modality.AUDIO],
            "input_audio_transcription": types.AudioTranscriptionConfig(),
            "speech_config": types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.config.voice
                    )
                )
            ),
            "system_instruction": types.Content(
                parts=[types.Part(text=self._build_system_instruction())]
            ),
            "tools": build_robot_tools(),
        }
        if self.config.video_fps > 0:
            kwargs["realtime_input_config"] = types.RealtimeInputConfig(
                turn_coverage=types.TurnCoverage.TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO,
            )
            kwargs["context_window_compression"] = types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow(),
            )
        return types.LiveConnectConfig(**kwargs)

    async def _dispatch_tool(
        self,
        name: str,
        args: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], list[types.FunctionResponsePart] | None]:
        args = args or {}
        if name == "see":
            meta, png_bytes = await self.robot.capture_camera_png()
            parts = None
            if png_bytes:
                parts = [
                    types.FunctionResponsePart(
                        inline_data=types.FunctionResponseBlob(
                            mime_type="image/png",
                            data=png_bytes,
                        )
                    )
                ]
            return meta, parts
        if name == "sing":
            mode = str(args.get("mode", "solo")).strip().lower()
            if mode == "chorale":
                return await self.robot.set_chorale(active=True), None
            song_req = str(args.get("song", "ode_to_joy"))
            chosen, pcm = await asyncio.to_thread(synthesize_duck_song, song_req)
            self.audio.enqueue_playback(pcm)
            dur_s = len(pcm) / 48000.0
            log.info("Singing solo duck song: %s (%.1fs)", chosen, dur_s)
            return (
                {
                    "ok": True,
                    "song": chosen,
                    "duration_sec": round(dur_s, 1),
                    "available_songs": sorted(DUCK_SONGS),
                    "message": f"Now singing '{chosen}' out loud with beak lip-sync! Keep any spoken comment very brief after the song.",
                },
                None,
            )
        if name == "play_hide_and_seek":
            hider = str(args.get("hider_name") or self.speaker_tracker.current_speaker or "Jacob")
            countdown = int(args.get("countdown_seconds") or 12)
            return await self.hide_seek.start(hider_name=hider, countdown_seconds=countdown), None
        if name == "found_hider":
            return await self.hide_seek.found_hider(), None
        if name == "keep_searching":
            return await self.hide_seek.keep_searching(), None
        if name == "stop_hide_and_seek":
            return await self.hide_seek.stop(), None
        if name == "remember_fact":
            person = args.get("person") or self.speaker_tracker.current_speaker
            return self.memory.remember(fact=str(args.get("fact", "")), person=person), None
        if name == "recall_memories":
            return (
                {
                    "ok": True,
                    "memories": self.memory.recall(
                        query=args.get("query"),
                        person=args.get("person"),
                    ),
                },
                None,
            )
        if name == "forget_fact":
            return (
                self.memory.forget(
                    query=str(args.get("query", "")),
                    person=args.get("person"),
                ),
                None,
            )
        return await self.robot.dispatch_tool(name, args), None

    async def _send_video_loop(self, session: Any) -> None:
        """Stream eye-camera PNG frames to Gemini Live at `config.video_fps` (default 1.0 fps)."""
        if self.config.video_fps <= 0 or self.robot.dry_run:
            return
        interval = 1.0 / self.config.video_fps
        logged_start = False
        consecutive_errors = 0
        while True:
            t0 = time.monotonic()
            try:
                meta, png_bytes = await self.robot.capture_camera_png(max_dim=426)
                if png_bytes:
                    await session.send_realtime_input(
                        video=types.Blob(data=png_bytes, mime_type="image/png")
                    )
                    consecutive_errors = 0
                    if not logged_start:
                        log.info(
                            "Live camera vision streaming at %.1f fps (%dx%d PNG, %d KB)",
                            self.config.video_fps,
                            meta.get("width", 0),
                            meta.get("height", 0),
                            len(png_bytes) // 1024,
                        )
                        logged_start = True
                else:
                    consecutive_errors += 1
                    if consecutive_errors in (1, 10):
                        log.warning("Live vision frame unavailable: %s", meta.get("output"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                consecutive_errors += 1
                if consecutive_errors in (1, 10):
                    log.warning("Live vision frame send error: %s", exc)
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.05, interval - elapsed))

    async def _lip_sync_loop(self) -> None:
        """Continuously mirror outgoing speaker audio RMS onto Microduck's hinged beak."""
        if self.robot.dry_run:
            return
        last_sent = -1.0
        try:
            while True:
                target = self.audio.current_mouth_level()
                # Smooth closing and avoid redundant IPC traffic while silent
                if abs(target - last_sent) >= 0.04 or (target == 0.0 and last_sent > 0.0):
                    await self.robot.set_mouth(target)
                    last_sent = target
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            await self.robot.close_mouth()
            raise

    async def _send_mic_loop(self, session) -> None:
        last_level_log = 0.0
        while True:
            pcm = await self.audio.mic_queue.get()
            now = time.monotonic()
            if now - last_level_log >= 3.0:
                arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
                if rms >= 500.0:
                    log.info("Mic speech activity (rms=%.0f)", rms)
                    last_level_log = now
            await session.send_realtime_input(
                audio=types.Blob(
                    data=pcm,
                    mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}",
                )
            )
            detected = self.speaker_tracker.feed(pcm)
            if detected:
                speaker_name, score = detected
                person_mem = self.memory.summary_for_person(speaker_name)
                hint = f"[Voice ID: {speaker_name} is now speaking (confidence {score:.2f})."
                if person_mem:
                    hint += f" Known memories about {speaker_name}: {person_mem}."
                hint += "]"
                log.info("Speaker identified: %s (score=%.2f)", speaker_name, score)
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=hint)]),
                    turn_complete=False,
                )

    async def _receive_loop(self, session) -> None:
        while True:
            got_any = False
            turn_audio_bytes = 0
            async for response in session.receive():
                got_any = True
                server_content = getattr(response, "server_content", None)
                if server_content is not None:
                    in_tx = getattr(server_content, "input_transcription", None)
                    if in_tx and getattr(in_tx, "text", None):
                        log.info("Heard: %s", in_tx.text.strip())
                    if getattr(server_content, "interrupted", False):
                        log.debug("Model output interrupted by user barge-in")
                        self.audio.clear_playback()

                    model_turn = getattr(server_content, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        for part in model_turn.parts:
                            inline_data = getattr(part, "inline_data", None)
                            if inline_data and inline_data.data:
                                if turn_audio_bytes == 0:
                                    log.info("Duck speaking...")
                                turn_audio_bytes += len(inline_data.data)
                                self.audio.enqueue_playback(inline_data.data)
                            elif getattr(part, "text", None):
                                log.info("Duck (text): %s", part.text)

                tool_call = getattr(response, "tool_call", None)
                if tool_call and getattr(tool_call, "function_calls", None):
                    fn_responses: list[types.FunctionResponse] = []
                    for fc in tool_call.function_calls:
                        log.info("Tool call: %s(%s)", fc.name, fc.args)
                        result, resp_parts = await self._dispatch_tool(fc.name, fc.args)
                        fn_responses.append(
                            types.FunctionResponse(
                                id=fc.id,
                                name=fc.name,
                                response=result,
                                parts=resp_parts,
                            )
                        )
                    await session.send_tool_response(function_responses=fn_responses)
            if turn_audio_bytes:
                log.info("Duck finished turn (%.2fs audio)", turn_audio_bytes / 48000.0)
                self.speaker_tracker.reset_buffer()
            if not got_any:
                log.info("Gemini Live session closed by server.")
                break

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        mode = "dry-run (no robotctl)" if self.robot.dry_run else "live robotctl"
        log.info(
            "Connecting to Gemini Live model=%s voice=%s robot=%s speakers=%s",
            self.config.model,
            self.config.voice,
            mode,
            self.speakers.names or "(none enrolled)",
        )
        eye_contact_started = False
        try:
            async with self.client.aio.live.connect(
                model=self.config.model,
                config=self._build_live_config(),
            ) as session:
                self._active_live_session = session
                log.info("Connected! Speak to Microduck (Ctrl+C to quit).")
                # Visual + physical "I'm listening!" cue: magenta LED + curious head-perk + duck greet
                await self.robot.set_flashlight("on", "magenta")
                await self.robot.do_action("curious")
                if self.config.eye_contact and not self.robot.dry_run:
                    follow_res = await self.robot.follow("person")
                    if follow_res.get("ok"):
                        eye_contact_started = True
                        log.info("Native 8 Hz NPU eye-contact & person-following enabled.")
                    else:
                        log.info(
                            "Native NPU eye-contact unavailable on current firmware (%s); using 1 fps Gemini vision.",
                            follow_res.get("output", "needs update"),
                        )
                played = await asyncio.to_thread(
                    play_duck_sound, "greet", output_device=self.config.output_device
                )
                if not played:
                    await asyncio.to_thread(
                        play_chime, [523.25, 783.99], output_device=self.config.output_device
                    )
                self.audio.start(loop)
                send_task = asyncio.create_task(self._send_mic_loop(session))
                recv_task = asyncio.create_task(self._receive_loop(session))
                lip_task = asyncio.create_task(self._lip_sync_loop())
                video_task = asyncio.create_task(self._send_video_loop(session))
                aux_tasks = (lip_task, video_task)
                try:
                    done, pending = await asyncio.wait(
                        {send_task, recv_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    for t in (send_task, recv_task, *aux_tasks):
                        t.cancel()
                    await asyncio.gather(send_task, recv_task, *aux_tasks, return_exceptions=True)
                    raise
                for task in (*pending, *aux_tasks):
                    task.cancel()
                await asyncio.gather(*pending, *aux_tasks, return_exceptions=True)
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            raise exc
        finally:
            self._active_live_session = None
            try:
                await asyncio.wait_for(self.hide_seek.stop(restore_led=False), timeout=2.0)
            except Exception:
                pass
            self.audio.stop()
            if eye_contact_started:
                try:
                    await asyncio.wait_for(self.robot.follow("off"), timeout=1.5)
                except Exception:
                    pass
            try:
                await asyncio.wait_for(self.robot.close_mouth(), timeout=1.5)
            except Exception:
                pass
            try:
                await asyncio.wait_for(self.robot.set_flashlight("off"), timeout=2.0)
            except Exception:
                pass

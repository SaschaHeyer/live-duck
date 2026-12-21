"""Gemini Live bidirectional audio + Microduck tool-calling session."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass

from google import genai
from google.genai import types

from live_duck.audio import AudioIO, INPUT_SAMPLE_RATE
from live_duck.robot import MicroduckController

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
DEFAULT_VOICE = "Puck"

DEFAULT_SYSTEM_PROMPT = (
    "You are Microduck, a tiny, playful 25 cm open-source biped duck robot built by "
    "Pollen Robotics. You have 15 motors, an articulated beak, a camera, microphones, "
    "and a speaker. Keep your spoken replies short, expressive, and conversational. "
    "You can use your robot tools to quack, perform physical skills/emotions, check "
    "what skills you know, or report your battery/health status."
)


def build_robot_tools() -> list[types.Tool]:
    """Build Gemini Live function declarations for Microduck actions."""
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="quack",
                    description="Make the Microduck robot play its built-in duck quack sound.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="do_action",
                    description=(
                        "Perform a physical Microduck skill or emotion "
                        "(for example: 'sad', 'polite-bow', or any skill from list_skills)."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "name": types.Schema(
                                type=types.Type.STRING,
                                description="Name of the Microduck skill or emotion to perform.",
                            )
                        },
                        required=["name"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="list_skills",
                    description="List the physical skills and policies currently installed on the Microduck.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="get_robot_health",
                    description="Check the Microduck's battery level, servo temperatures, and daemon health.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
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


class LiveDuckSession:
    """Runs the real-time Gemini Live <-> Microduck audio and tool loop."""

    def __init__(self, config: LiveDuckConfig) -> None:
        self.config = config
        self.robot = MicroduckController(dry_run=config.dry_run_robot)
        self.audio = AudioIO(
            input_device=config.input_device,
            output_device=config.output_device,
            half_duplex=config.half_duplex,
        )

    def _build_live_config(self) -> types.LiveConnectConfig:
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.config.voice
                    )
                )
            ),
            system_instruction=types.Content(
                parts=[types.Part.from_text(text=self.config.system_prompt)]
            ),
            tools=build_robot_tools(),
        )

    async def _send_mic_loop(self, session: genai.live.AsyncSession) -> None:
        mime = f"audio/pcm;rate={INPUT_SAMPLE_RATE}"
        while True:
            chunk = await self.audio.mic_queue.get()
            await session.send_realtime_input(
                audio=types.Blob(data=chunk, mime_type=mime)
            )

    async def _receive_loop(self, session: genai.live.AsyncSession) -> None:
        while True:
            async for response in session.receive():
                # Handle barge-in / interruption
                server_content = getattr(response, "server_content", None)
                if server_content is not None:
                    if getattr(server_content, "interrupted", False):
                        log.debug("Model interrupted — clearing playback buffer")
                        self.audio.clear_playback()

                    model_turn = getattr(server_content, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        for part in model_turn.parts:
                            inline = getattr(part, "inline_data", None)
                            if inline and inline.data:
                                self.audio.enqueue_playback(inline.data)
                            text = getattr(part, "text", None)
                            if text:
                                log.info("Duck: %s", text.strip())

                # Handle tool calls from Gemini Live
                tool_call = getattr(response, "tool_call", None)
                if tool_call and getattr(tool_call, "function_calls", None):
                    fn_responses: list[types.FunctionResponse] = []
                    for fc in tool_call.function_calls:
                        log.info("Tool call: %s(%s)", fc.name, fc.args)
                        result = await self.robot.dispatch_tool(fc.name, fc.args)
                        fn_responses.append(
                            types.FunctionResponse(
                                id=fc.id,
                                name=fc.name,
                                response=result,
                            )
                        )
                    await session.send_tool_response(function_responses=fn_responses)

    async def run(self) -> None:
        client = genai.Client(api_key=self.config.api_key)
        live_config = self._build_live_config()
        loop = asyncio.get_running_loop()

        mode = "dry-run (no robotctl)" if self.robot.dry_run else "live robotctl"
        log.info(
            "Connecting to Gemini Live model=%s voice=%s robot=%s",
            self.config.model,
            self.config.voice,
            mode,
        )

        self.audio.start(loop)
        try:
            async with client.aio.live.connect(
                model=self.config.model,
                config=live_config,
            ) as session:
                log.info("Connected! Speak to your Microduck (Ctrl+C to stop).")
                send_task = asyncio.create_task(self._send_mic_loop(session))
                recv_task = asyncio.create_task(self._receive_loop(session))
                done, pending = await asyncio.wait(
                    [send_task, recv_task],
                    return_when=asyncio.FIRST_EXCEPTION,
                )
                for task in pending:
                    task.cancel()
                for task in done:
                    exc = task.exception()
                    if exc is not None:
                        raise exc
        finally:
            self.audio.stop()

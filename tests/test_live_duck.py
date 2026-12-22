"""Unit tests for live-duck."""

from __future__ import annotations

import asyncio

from live_duck.cli import parse_args
from live_duck.robot import MicroduckController
from live_duck.session import build_robot_tools


def test_robot_dry_run_dispatch():
    ctrl = MicroduckController(dry_run=True)

    res_quack = asyncio.run(ctrl.dispatch_tool("quack", {}))
    assert res_quack["ok"] is True
    assert res_quack["dry_run"] is True
    assert "robotctl quack" in res_quack["output"]

    res_action = asyncio.run(ctrl.dispatch_tool("do_action", {"name": "sad"}))
    assert res_action["ok"] is True
    assert "robotctl robot do sad" in res_action["output"]

    res_bad = asyncio.run(ctrl.dispatch_tool("do_action", {"name": "sad; rm -rf /"}))
    assert res_bad["ok"] is False

    res_sit = asyncio.run(ctrl.dispatch_tool("sit_or_stand", {}))
    assert res_sit["ok"] is True
    assert "robotctl robot do sit_toggle" in res_sit["output"]

    res_look = asyncio.run(ctrl.dispatch_tool("look", {"direction": "left"}))
    assert res_look["ok"] is True
    assert "robotctl robot look 1.0 0.7 0.0" in res_look["output"]

    res_light = asyncio.run(ctrl.dispatch_tool("set_flashlight", {"state": "on", "color": "blue"}))
    assert res_light["ok"] is True
    assert "robotctl flashlight on --color blue" in res_light["output"]

    res_wake = asyncio.run(ctrl.dispatch_tool("wake_up", {}))
    assert res_wake["ok"] is True
    assert "robotctl robot enable" in res_wake["output"]

    res_relax = asyncio.run(ctrl.dispatch_tool("relax_motors", {}))
    assert res_relax["ok"] is True
    assert "robotctl robot relax --yes" in res_relax["output"]

    res_walk = asyncio.run(
        ctrl.dispatch_tool("walk", {"direction": "forward", "duration": 2.0, "speed": 1.0})
    )
    assert res_walk["ok"] is True
    assert res_walk["dry_run"] is True
    assert "walk forward for 2.0s" in res_walk["output"]

    res_walk_bad = asyncio.run(ctrl.dispatch_tool("walk", {"direction": "fly"}))
    assert res_walk_bad["ok"] is False

    res_stop = asyncio.run(ctrl.dispatch_tool("stop_walking", {}))
    assert res_stop["ok"] is True
    assert "robot.stop" in res_stop["output"]

    res_auto = asyncio.run(ctrl.dispatch_tool("set_autonomous", {"enabled": True}))
    assert res_auto["ok"] is True
    assert "robotctl autonomous on" in res_auto["output"]

    res_follow = asyncio.run(ctrl.dispatch_tool("follow", {"target": "person"}))
    assert res_follow["ok"] is True
    assert "follow" in res_follow["output"]

    res_vet = asyncio.run(ctrl.dispatch_tool("get_vetbook", {}))
    assert res_vet["ok"] is True
    assert "robotctl vetbook --json" in res_vet["output"]

    meta_cam, png_cam = asyncio.run(ctrl.capture_camera_png())
    assert meta_cam["ok"] is True and meta_cam["dry_run"] is True and png_cam is None

    res_unknown = asyncio.run(ctrl.dispatch_tool("nonexistent", {}))
    assert res_unknown["ok"] is False


def test_build_robot_tools():
    tools = build_robot_tools()
    assert len(tools) == 1
    names = {fd.name for fd in tools[0].function_declarations}
    assert names == {
        "quack",
        "sit_or_stand",
        "do_action",
        "look",
        "set_flashlight",
        "wake_up",
        "relax_motors",
        "walk",
        "stop_walking",
        "see",
        "sing",
        "set_autonomous",
        "follow",
        "get_vetbook",
        "play_hide_and_seek",
        "found_hider",
        "keep_searching",
        "stop_hide_and_seek",
        "list_skills",
        "get_robot_health",
        "remember_fact",
        "recall_memories",
        "forget_fact",
    }


def test_cli_parse_args():
    args = parse_args(["--voice", "Aoede", "--no-half-duplex", "--input-device", "2"])
    assert args.voice == "Aoede"
    assert args.half_duplex is False
    assert args.input_device == "2"


def test_memory_store_persistence_and_people(tmp_path):
    from live_duck.memory import MemoryStore

    mem_file = tmp_path / "memory.json"
    store = MemoryStore(path=mem_file)
    r1 = store.remember("Likes espresso", person="Sascha")
    assert r1["ok"] and not r1["duplicate"]
    r2 = store.remember("likes espresso", person="sascha")
    assert r2["duplicate"]
    store.remember("Microduck lives on the desk")

    # Reload from disk
    reloaded = MemoryStore(path=mem_file)
    assert "Sascha" in reloaded.summary_for_prompt()
    assert "Likes espresso" in reloaded.summary_for_person("Sascha")
    assert len(reloaded.recall(person="Sascha")) == 1
    assert len(reloaded.recall(query="desk")) == 1

    f = reloaded.forget("espresso", person="Sascha")
    assert f["removed"] == 1
    assert reloaded.summary_for_person("Sascha") == ""


def _synth_voice(f0: float, duration_sec: float = 1.5, sr: int = 16000) -> bytes:
    import numpy as np

    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Rich harmonic signal with distinct spectral tilt per speaker
    sig = (
        0.5 * np.sin(2 * np.pi * f0 * t)
        + 0.3 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.2 * np.sin(2 * np.pi * 3 * f0 * t)
        + 0.15 * np.sin(2 * np.pi * 5 * f0 * t)
    )
    # Modulate amplitude slightly like speech syllables
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3.5 * t)
    pcm = np.clip(sig * env * 12000, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def test_speaker_store_enroll_and_identify(tmp_path):
    from live_duck.speaker import SpeakerStore, SpeakerStreamTracker

    store = SpeakerStore(path=tmp_path / "speakers.json")
    voice_a = _synth_voice(120.0)  # Deeper voice
    voice_b = _synth_voice(290.0)  # Higher voice

    assert store.enroll("Sascha", voice_a)
    assert store.enroll("Alex", voice_b)
    assert store.names == ["Alex", "Sascha"]

    name_a, score_a = store.identify(voice_a, threshold=0.80)
    assert name_a == "Sascha"
    assert score_a > 0.90

    name_b, score_b = store.identify(voice_b, threshold=0.80)
    assert name_b == "Alex"
    assert score_b > 0.90

    # Silence should return None
    silence = b"\x00\x00" * 16000
    assert store.identify(silence)[0] is None

    # Stream tracker detects speaker change once
    tracker = SpeakerStreamTracker(store=store, window_sec=1.0, cooldown_sec=0.0)
    det = tracker.feed(voice_a)
    assert det is not None and det[0] == "Sascha"
    assert tracker.feed(voice_a) is None  # Same speaker -> no duplicate event
    det2 = tracker.feed(voice_b)
    assert det2 is not None and det2[0] == "Alex"

    # Short utterance after a pause switches cleanly without previous-speaker bleed
    chunk_tracker = SpeakerStreamTracker(
        store=store, window_sec=1.0, cooldown_sec=0.0, silence_flush_sec=0.25, min_utterance_sec=0.55
    )
    chunk_size = 16000 * 2 // 25  # 40ms chunks
    short_b = _synth_voice(290.0, duration_sec=0.70)
    short_a = _synth_voice(120.0, duration_sec=0.70)
    pause_40ms = b"\x00\x00" * (16000 // 25)

    # First speaker (Alex) speaks 0.7s then pauses 0.32s -> detected on pause
    matched = None
    for i in range(0, len(short_b), chunk_size):
        matched = chunk_tracker.feed(short_b[i : i + chunk_size]) or matched
    for _ in range(8):
        matched = chunk_tracker.feed(pause_40ms) or matched
    assert matched is not None and matched[0] == "Alex"

    # Second speaker (Sascha) asks a short 0.7s question then pauses -> switches cleanly to Sascha
    matched2 = None
    for i in range(0, len(short_a), chunk_size):
        matched2 = chunk_tracker.feed(short_a[i : i + chunk_size]) or matched2
    for _ in range(8):
        matched2 = chunk_tracker.feed(pause_40ms) or matched2
    assert matched2 is not None and matched2[0] == "Sascha"
    assert chunk_tracker.last_result is not None and chunk_tracker.last_result["matched"] == "Sascha"


def test_cli_subcommands_parse():
    from live_duck.cli import parse_args

    a1 = parse_args(["enroll", "Sascha", "--duration", "5"])
    assert a1.command == "enroll" and a1.name == "Sascha" and a1.duration == 5.0

    a2 = parse_args(["speakers", "--remove", "Sascha"])
    assert a2.command == "speakers" and a2.remove == "Sascha"

    a3 = parse_args(["memories", "--clear"])
    assert a3.command == "memories" and a3.clear is True


def test_speaker_score_all_and_ui_cli(tmp_path):
    from live_duck.cli import parse_args
    from live_duck.speaker import SpeakerStore

    store = SpeakerStore(path=tmp_path / "speakers.json")
    va = _synth_voice(125.0)
    vb = _synth_voice(285.0)
    assert store.enroll("Sascha", va)
    assert store.enroll("Alex", vb)

    res = store.score_all(va, threshold=0.80)
    assert res["matched"] == "Sascha"
    assert res["speech_detected"] is True
    assert len(res["scores"]) == 2
    assert res["scores"][0]["name"] == "Sascha"

    args = parse_args(["ui", "--port", "9000", "--no-browser"])
    assert args.command == "ui" and args.port == 9000 and args.no_browser is True


def test_pad_toggle_event_parsing_and_chime():
    from live_duck.cli import parse_args
    from live_duck.pad_toggle import BTN_WEST_CODE, extract_key_presses, synthesize_chime

    msg = {
        "jsonrpc": "2.0",
        "method": "pad.report",
        "params": {
            "report": "frame",
            "seq": 42,
            "events": [
                {"kind": 1, "code": BTN_WEST_CODE, "value": 1, "name": "BTN_WEST"},
                {"kind": 1, "code": BTN_WEST_CODE, "value": 0, "name": "BTN_WEST"},
                {"kind": 3, "code": 0, "value": 128, "name": "ABS_X"},
            ],
        },
    }
    assert extract_key_presses(msg) == [(BTN_WEST_CODE, "BTN_WEST")]
    assert extract_key_presses({"method": "pad.report", "params": {"report": "detached"}}) == []

    pcm = synthesize_chime([523.25, 783.99])
    assert len(pcm) > 4000 and len(pcm) % 2 == 0

    args = parse_args(["pad-toggle", "--button-code", "0x132"])
    assert args.command == "pad-toggle" and args.button_code == 306


def test_walk_over_mock_robotd_unix_socket():
    import json
    import tempfile
    from pathlib import Path

    received: list[dict] = []

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="duck_") as d:
        sock_path = str(Path(d) / "robotd.sock")

        async def _run_test():
            async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
                while True:
                    line = await reader.readline()
                    if not line:
                        break
                    req = json.loads(line.decode("utf-8"))
                    received.append(req)
                    method = req.get("method")
                    if method == "hello":
                        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"api_version": 61}}
                    else:
                        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"accepted": True}}
                    writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                    await writer.drain()
                writer.close()

            server = await asyncio.start_unix_server(handle, path=sock_path)
            async with server:
                ctrl = MicroduckController(dry_run=False, robot_socket=sock_path)
                res = await ctrl.walk(direction="turn_left", duration=0.35, speed=1.0)
                assert res["ok"] is True
                assert "Walked turn_left" in res["output"]

        asyncio.run(_run_test())

    methods = [r["method"] for r in received]
    assert methods[0] == "hello"
    assert "robot.move" in methods
    assert methods[-1] == "robot.stop"
    move_req = next(r for r in received if r["method"] == "robot.move")
    assert move_req["params"] == {"vx": 0.0, "vy": 0.0, "vyaw": 0.75}


def test_uyvy_to_png_and_duck_songs():
    import numpy as np
    from live_duck.media import downsample_rgb, encode_rgb_png, synthesize_duck_song, uyvy_to_rgb

    # Synthetic 16x8 neutral gray UYVY frame (U=128, Y=180, V=128, Y=180)
    raw = bytes([128, 180, 128, 180]) * (8 * 8)
    rgb = uyvy_to_rgb(raw, width=16, height=8, rotate=90)
    assert rgb.shape == (16, 8, 3)  # rotated 90 deg swaps 8x16 -> 16x8
    assert int(rgb[0, 0, 0]) == 180

    small = downsample_rgb(rgb, max_dim=8)
    assert max(small.shape[:2]) <= 8

    png = encode_rgb_png(small)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"IEND" in png

    name, pcm = synthesize_duck_song("happy birthday")
    assert name == "happy_birthday"
    assert len(pcm) > 48000 and len(pcm) % 2 == 0
    arr = np.frombuffer(pcm, dtype=np.int16)
    assert int(np.max(np.abs(arr))) > 5000


def test_beak_lip_sync_envelope_and_mouth_ipc():
    import json
    import tempfile
    from pathlib import Path
    import numpy as np
    from live_duck.audio import AudioIO

    audio = AudioIO()
    t = np.linspace(0, 0.2, int(24000 * 0.2), endpoint=False)
    loud_pcm = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16).tobytes()
    audio.enqueue_playback(loud_pcm)
    assert audio.current_mouth_level() > 0.3
    audio.clear_playback()
    assert audio.current_mouth_level() == 0.0

    received: list[dict] = []
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="duck_m_") as d:
        sock_path = str(Path(d) / "robotd.sock")

        async def _run():
            async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
                while True:
                    line = await reader.readline()
                    if not line:
                        break
                    req = json.loads(line.decode("utf-8"))
                    received.append(req)
                    resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"accepted": True}}
                    writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                    await writer.drain()
                writer.close()

            server = await asyncio.start_unix_server(handle, path=sock_path)
            async with server:
                ctrl = MicroduckController(dry_run=False, robot_socket=sock_path)
                assert await ctrl.set_mouth(0.75) is True
                await ctrl.close_mouth()

        asyncio.run(_run())

    assert [r["method"] for r in received] == ["robot.mouth", "robot.mouth"]
    assert received[0]["params"] == {"open": 0.75}
    assert received[1]["params"] == {"open": 0.0}


def test_see_tool_returns_inline_function_response_part(tmp_path):
    from live_duck.session import LiveDuckConfig, LiveDuckSession

    sess = LiveDuckSession(
        LiveDuckConfig(
            api_key="test-key",
            dry_run_robot=True,
            memory_path=tmp_path / "mem.json",
            speakers_path=tmp_path / "spk.json",
        )
    )
    fake_png = b"\x89PNG\r\n\x1a\nfake"

    async def fake_capture(max_dim: int = 480):
        return ({"ok": True, "width": 426, "height": 240}, fake_png)

    sess.robot.capture_camera_png = fake_capture  # type: ignore[method-assign]

    res, parts = asyncio.run(sess._dispatch_tool("see", {}))
    assert res["ok"] is True
    assert parts is not None and len(parts) == 1
    assert parts[0].inline_data.mime_type == "image/png"
    assert parts[0].inline_data.data == fake_png


def test_continuous_video_config_and_loop(tmp_path):
    from google.genai import types
    from live_duck.session import LiveDuckConfig, LiveDuckSession

    args = parse_args(["--video-fps", "0.5", "--no-eye-contact"])
    assert args.video_fps == 0.5
    assert args.eye_contact is False
    defaults = parse_args([])
    assert defaults.video_fps == 1.0
    assert defaults.eye_contact is True

    sess = LiveDuckSession(
        LiveDuckConfig(
            api_key="test-key",
            dry_run_robot=False,
            video_fps=20.0,
            memory_path=tmp_path / "mem.json",
            speakers_path=tmp_path / "spk.json",
        )
    )
    cfg = sess._build_live_config()
    assert cfg.context_window_compression is not None
    assert cfg.realtime_input_config.turn_coverage == types.TurnCoverage.TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO

    fake_png = b"\x89PNG\r\n\x1a\nframe"
    sent: list[dict] = []

    async def fake_capture(max_dim: int = 426):
        return ({"ok": True, "width": 426, "height": 240}, fake_png)

    sess.robot.capture_camera_png = fake_capture  # type: ignore[method-assign]

    class FakeSession:
        async def send_realtime_input(self, **kwargs):
            sent.append(kwargs)
            if len(sent) >= 2:
                raise asyncio.CancelledError()

    async def _run():
        try:
            await sess._send_video_loop(FakeSession())
        except asyncio.CancelledError:
            pass

    asyncio.run(_run())
    assert len(sent) == 2
    assert sent[0]["video"].mime_type == "image/png"
    assert sent[0]["video"].data == fake_png


def test_hide_and_seek_sensors_and_flow():
    from live_duck.hide_seek import (
        HideAndSeekGame,
        PersonSighting,
        compute_front_distance_mm,
        extract_best_person,
    )

    # 8x8 ToF frame with a wall at 320 mm in the center and 2000 mm elsewhere
    dists = [2000] * 64
    for r in range(2, 6):
        for c in range(2, 6):
            dists[r * 8 + c] = 320
    frame = {"rows": 8, "cols": 8, "distance_mm": dists, "status": [5] * 64}
    assert compute_front_distance_mm(frame) == 320

    # NPU ObjectsSeen extracts strongest person and ignores ducks
    obs = {
        "objects": [
            {"label": "duck", "score": 0.92, "ray": [0.0, 0.0]},
            {"label": "person", "score": 0.78, "ray": [-0.25, 0.05], "clipped": False},
            {"label": "person", "score": 0.30, "ray": [0.5, 0.0], "clipped": False},
        ]
    }
    p = extract_best_person(obs)
    assert p is not None and p.score == 0.78 and p.ray_x == -0.25

    # Full dry-run game start -> keep_searching -> found_hider -> stop
    hints: list[str] = []

    async def fake_notify(text: str):
        hints.append(text)

    async def _run():
        ctrl = MicroduckController(dry_run=True)
        game = HideAndSeekGame(robot=ctrl, notify_gemini=fake_notify)
        res = await game.start(hider_name="Jacob", countdown_seconds=5)
        assert res["ok"] is True and res["state"] == "counting" and game.hider_name == "Jacob"

        # Simulate spotting a bystander -> keep_searching resumes seeking
        ks = await game.keep_searching()
        assert ks["ok"] is True and ks["state"] == "seeking"

        # Simulate finding Jacob -> celebrates and stops cleanly
        found = await game.found_hider()
        assert found["ok"] is True and found["state"] == "found"
        assert not game.is_active

    asyncio.run(_run())

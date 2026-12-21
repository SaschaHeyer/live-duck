"""Microduck robot control via `robotctl` with automatic dry-run fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Any

from live_duck.media import downsample_rgb, encode_rgb_png, uyvy_to_rgb

log = logging.getLogger(__name__)

DEFAULT_ROBOTD_SOCKET = "/run/robotd.sock"
WALK_MAX_DURATION_S = 3.0
WALK_MIN_DURATION_S = 0.3
WALK_STEP_INTERVAL_S = 0.10

# (vx m/s forward, vy m/s left, vyaw rad/s left)
WALK_PRESETS: dict[str, tuple[float, float, float]] = {
    "forward": (0.18, 0.0, 0.0),
    "ahead": (0.18, 0.0, 0.0),
    "backward": (-0.14, 0.0, 0.0),
    "back": (-0.14, 0.0, 0.0),
    "left": (0.0, 0.14, 0.0),
    "strafe_left": (0.0, 0.14, 0.0),
    "right": (0.0, -0.14, 0.0),
    "strafe_right": (0.0, -0.14, 0.0),
    "turn_left": (0.0, 0.0, 0.75),
    "turn_right": (0.0, 0.0, -0.75),
    "spin_left": (0.0, 0.0, 1.1),
    "spin": (0.0, 0.0, 1.1),
    "spin_right": (0.0, 0.0, -1.1),
}


@dataclass
class RobotResult:
    ok: bool
    output: str
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "output": self.output, "dry_run": self.dry_run}


class MicroduckController:
    """Thin async wrapper around Microduck's `robotctl` CLI.

    When `robotctl` is not found on PATH (e.g. when testing on a laptop),
    commands automatically run in dry-run mode so you can test the full
    Gemini Live tool-calling loop without the robot.
    """

    def __init__(
        self,
        dry_run: bool | None = None,
        timeout: float = 10.0,
        robot_socket: str = DEFAULT_ROBOTD_SOCKET,
    ) -> None:
        self._robotctl = shutil.which("robotctl")
        if dry_run is None:
            self.dry_run = self._robotctl is None
        else:
            self.dry_run = dry_run
        self.timeout = timeout
        self.robot_socket = robot_socket
        self._walk_cancel = asyncio.Event()
        self._mouth_reader: asyncio.StreamReader | None = None
        self._mouth_writer: asyncio.StreamWriter | None = None
        self._mouth_req_id = 1
        self._mouth_lock = asyncio.Lock()

    async def _run(self, *args: str) -> RobotResult:
        cmd = ["robotctl", *args]
        if self.dry_run:
            msg = f"[dry-run] would run: {' '.join(cmd)}"
            log.info(msg)
            return RobotResult(ok=True, output=msg, dry_run=True)

        log.info("Running: %s", " ".join(cmd))
        try:
            proc = await asyncio.create_subprocess_exec(
                self._robotctl or "robotctl",
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=self.timeout
            )
        except asyncio.TimeoutError:
            return RobotResult(ok=False, output=f"Command timed out: {' '.join(cmd)}")
        except Exception as exc:
            return RobotResult(ok=False, output=f"Failed to run robotctl: {exc}")

        out = stdout.decode("utf-8", errors="replace").strip()
        err = stderr.decode("utf-8", errors="replace").strip()
        combined = out if not err else (f"{out}\n{err}".strip())
        return RobotResult(ok=(proc.returncode == 0), output=combined or "ok")

    async def quack(self) -> dict[str, Any]:
        """Make the Microduck quack."""
        res = await self._run("quack")
        return res.to_dict()

    async def do_action(self, name: str) -> dict[str, Any]:
        """Trigger a Microduck skill or emotion via `robotctl robot do <name>`."""
        clean = name.strip()
        if not clean or any(c in clean for c in ";&|$`\n\r"):
            return RobotResult(ok=False, output=f"Invalid action name: {name!r}").to_dict()
        res = await self._run("robot", "do", clean)
        # `robotctl robot do` returns immediately after queuing the skill; give physical
        # motions a brief settle window so Gemini doesn't ask "how was that?" before it moves.
        if res.ok and not self.dry_run and clean in {
            "sit_toggle", "roulade", "kick_left", "kick_right", "ground_pick"
        }:
            await asyncio.sleep(1.5)
        return res.to_dict()

    async def sit_or_stand(self) -> dict[str, Any]:
        """Toggle between sitting down and standing up (`robotctl robot do sit_toggle`)."""
        return await self.do_action("sit_toggle")

    async def wake_up(self) -> dict[str, Any]:
        """Power joints (`robot init`) and hand control to the balancing policy (`robot enable`)."""
        r1 = await self._run("robot", "init")
        if not r1.ok:
            return r1.to_dict()
        r2 = await self._run("robot", "enable")
        return r2.to_dict()

    async def relax_motors(self) -> dict[str, Any]:
        """Cut motor torque (`robotctl robot relax --yes`). Robot will go limp."""
        res = await self._run("robot", "relax", "--yes")
        return res.to_dict()

    async def look(self, direction: str) -> dict[str, Any]:
        """Point the duck's head/camera in a named direction via `robotctl robot look X Y Z`."""
        presets: dict[str, tuple[str, str, str]] = {
            "ahead": ("1.0", "0.0", "0.0"),
            "center": ("1.0", "0.0", "0.0"),
            "forward": ("1.0", "0.0", "0.0"),
            "left": ("1.0", "0.7", "0.0"),
            "right": ("1.0", "-0.7", "0.0"),
            "up": ("1.0", "0.0", "0.55"),
            "down": ("1.0", "0.0", "-0.45"),
            "up_left": ("1.0", "0.6", "0.45"),
            "up_right": ("1.0", "-0.6", "0.45"),
        }
        key = direction.strip().lower().replace("-", "_").replace(" ", "_")
        coords = presets.get(key)
        if coords is None:
            return RobotResult(
                ok=False,
                output=f"Unknown direction {direction!r}. Choose one of: {', '.join(sorted(presets))}",
            ).to_dict()
        res = await self._run("robot", "look", *coords)
        return res.to_dict()

    async def set_flashlight(self, state: str = "on", color: str | None = None) -> dict[str, Any]:
        """Control the face RGB flashlight (`robotctl flashlight on|off [--color ...]`)."""
        clean_state = state.strip().lower()
        if clean_state not in {"on", "off", "toggle"}:
            return RobotResult(ok=False, output=f"Invalid flashlight state: {state!r}").to_dict()
        args = ["flashlight", clean_state]
        if color:
            clean_color = color.strip().lower()
            valid_colors = {"white", "red", "green", "blue", "yellow", "cyan", "magenta"}
            if clean_color not in valid_colors:
                return RobotResult(
                    ok=False,
                    output=f"Invalid color {color!r}. Valid colors: {', '.join(sorted(valid_colors))}",
                ).to_dict()
            args.extend(["--color", clean_color])
        res = await self._run(*args)
        return res.to_dict()

    async def _rpc_call(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req_id: int,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params if params is not None else {},
        }
        writer.write((json.dumps(payload) + "\n").encode("utf-8"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.readline(), timeout=2.0)
        if not raw:
            return {"error": {"message": "robotd closed socket"}}
        try:
            return json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            return {"error": {"message": f"invalid JSON from robotd: {exc}"}}

    async def walk(
        self,
        direction: str = "forward",
        duration: float = 1.5,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        """Walk or turn Microduck by streaming `robot.move` intents to `robotd.sock`.

        Duration is safely clamped to [0.3, 3.0] seconds and always ends with `robot.stop`.
        """
        key = direction.strip().lower().replace("-", "_").replace(" ", "_")
        preset = WALK_PRESETS.get(key)
        if preset is None:
            return RobotResult(
                ok=False,
                output=(
                    f"Unknown walk direction {direction!r}. Choose one of: "
                    + ", ".join(sorted(WALK_PRESETS))
                ),
            ).to_dict()

        try:
            dur = max(WALK_MIN_DURATION_S, min(WALK_MAX_DURATION_S, float(duration)))
        except (TypeError, ValueError):
            dur = 1.5
        try:
            spd = max(0.4, min(1.5, float(speed)))
        except (TypeError, ValueError):
            spd = 1.0

        vx, vy, vyaw = (round(preset[0] * spd, 3), round(preset[1] * spd, 3), round(preset[2] * spd, 3))

        if self.dry_run:
            msg = (
                f"[dry-run] would walk {key} for {dur:.1f}s "
                f"(vx={vx}, vy={vy}, vyaw={vyaw}) via {self.robot_socket}"
            )
            log.info(msg)
            return RobotResult(ok=True, output=msg, dry_run=True).to_dict()

        self._walk_cancel.clear()
        log.info("Walking %s for %.1fs (vx=%.2f, vy=%.2f, vyaw=%.2f)", key, dur, vx, vy, vyaw)
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.robot_socket), timeout=2.0
            )
        except Exception as exc:
            return RobotResult(
                ok=False,
                output=f"Could not connect to robotd at {self.robot_socket}: {exc}",
            ).to_dict()

        req_id = 1
        sent = 0
        try:
            # Optional hello handshake so `robotctl monitor` attributes motion to live-duck
            await self._rpc_call(
                reader,
                writer,
                req_id,
                "hello",
                {"api_version": 61, "client": "live-duck"},
            )
            req_id += 1

            deadline = time.monotonic() + dur
            while time.monotonic() < deadline and not self._walk_cancel.is_set():
                resp = await self._rpc_call(
                    reader,
                    writer,
                    req_id,
                    "robot.move",
                    {"vx": vx, "vy": vy, "vyaw": vyaw},
                )
                req_id += 1
                if "error" in resp:
                    msg = resp["error"].get("message", str(resp["error"]))
                    return RobotResult(ok=False, output=f"robot.move error: {msg}").to_dict()
                res_obj = resp.get("result") or {}
                if res_obj.get("accepted") is False:
                    reason = res_obj.get("reason") or "refused (check robot is standing and enabled)"
                    return RobotResult(ok=False, output=f"Walk refused: {reason}").to_dict()
                sent += 1
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(
                        self._walk_cancel.wait(),
                        timeout=min(WALK_STEP_INTERVAL_S, remaining),
                    )
                except asyncio.TimeoutError:
                    pass

            status = "stopped early" if self._walk_cancel.is_set() else "done"
            return RobotResult(
                ok=True,
                output=f"Walked {key} for {dur:.1f}s ({sent} ticks, {status})",
            ).to_dict()
        except Exception as exc:
            return RobotResult(ok=False, output=f"Walk failed: {exc}").to_dict()
        finally:
            try:
                await self._rpc_call(reader, writer, req_id, "robot.stop", {})
            except Exception:
                pass
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def stop_walking(self) -> dict[str, Any]:
        """Immediately halt Microduck walking (`robot.stop` over `robotd.sock`)."""
        self._walk_cancel.set()
        if self.dry_run:
            msg = f"[dry-run] would send robot.stop via {self.robot_socket}"
            log.info(msg)
            return RobotResult(ok=True, output=msg, dry_run=True).to_dict()

        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.robot_socket), timeout=2.0
            )
        except Exception as exc:
            return RobotResult(
                ok=False,
                output=f"Could not connect to robotd at {self.robot_socket}: {exc}",
            ).to_dict()
        try:
            resp = await self._rpc_call(reader, writer, 1, "robot.stop", {})
            if "error" in resp:
                return RobotResult(ok=False, output=f"robot.stop error: {resp['error']}").to_dict()
            return RobotResult(ok=True, output="Stopped walking").to_dict()
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def set_mouth(self, open_amount: float) -> bool:
        """Set Microduck's beak openness (0.0 closed .. 1.0 open) via `robot.mouth`."""
        if self.dry_run:
            return True
        clamped = round(max(0.0, min(1.0, float(open_amount))), 3)
        async with self._mouth_lock:
            for attempt in range(2):
                try:
                    if self._mouth_writer is None or self._mouth_writer.is_closing():
                        self._mouth_reader, self._mouth_writer = await asyncio.wait_for(
                            asyncio.open_unix_connection(self.robot_socket), timeout=1.0
                        )
                        self._mouth_req_id = 1
                    assert self._mouth_reader is not None and self._mouth_writer is not None
                    resp = await self._rpc_call(
                        self._mouth_reader,
                        self._mouth_writer,
                        self._mouth_req_id,
                        "robot.mouth",
                        {"open": clamped},
                    )
                    self._mouth_req_id += 1
                    return "error" not in resp
                except Exception:
                    await self._drop_mouth_conn()
                    if attempt == 1:
                        return False
        return False

    async def _drop_mouth_conn(self) -> None:
        if self._mouth_writer is not None:
            try:
                self._mouth_writer.close()
                await self._mouth_writer.wait_closed()
            except Exception:
                pass
        self._mouth_reader = None
        self._mouth_writer = None

    async def close_mouth(self) -> None:
        """Close beak to 0.0 and release the persistent mouth IPC socket."""
        try:
            await self.set_mouth(0.0)
        finally:
            async with self._mouth_lock:
                await self._drop_mouth_conn()

    async def capture_camera_png(self, max_dim: int = 480) -> tuple[dict[str, Any], bytes | None]:
        """Capture a live eye-camera frame via `robotctl frame` and encode as upright PNG."""
        if self.dry_run:
            return (
                {
                    "ok": True,
                    "dry_run": True,
                    "output": "[dry-run] would capture eye camera frame via robotctl frame",
                },
                None,
            )

        fd, tmp_path = tempfile.mkstemp(prefix="live_duck_frame_", suffix=".uyvy")
        os.close(fd)
        try:
            proc = await asyncio.create_subprocess_exec(
                self._robotctl or "robotctl",
                "frame",
                "--output",
                tmp_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode != 0:
                err_txt = (stderr or stdout).decode("utf-8", errors="replace").strip()
                return ({"ok": False, "output": f"Camera snapshot failed: {err_txt}"}, None)

            meta_line = stderr.decode("utf-8", errors="replace").strip().splitlines()[-1]
            header = json.loads(meta_line)
            width = int(header["width"])
            height = int(header["height"])
            rotate = int(header.get("rotate", 0))
            with open(tmp_path, "rb") as fh:
                raw_uyvy = fh.read()

            def _encode() -> tuple[bytes, int, int]:
                rgb = uyvy_to_rgb(raw_uyvy, width=width, height=height, rotate=rotate)
                small = downsample_rgb(rgb, max_dim=max_dim)
                return encode_rgb_png(small), int(small.shape[1]), int(small.shape[0])

            png_bytes, out_w, out_h = await asyncio.to_thread(_encode)
            log.info("Captured camera frame %dx%d PNG (%d KB)", out_w, out_h, len(png_bytes) // 1024)
            return (
                {
                    "ok": True,
                    "width": out_w,
                    "height": out_h,
                    "bytes": len(png_bytes),
                    "message": "Fresh live camera image sent to you. Describe what you see right now.",
                },
                png_bytes,
            )
        except Exception as exc:
            return ({"ok": False, "output": f"Camera capture error: {exc}"}, None)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    async def set_autonomous(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable autonomous wandering (`robotctl autonomous on|off`)."""
        state = "on" if enabled else "off"
        res = await self._run("autonomous", state)
        return res.to_dict()

    async def follow(self, target: str = "person") -> dict[str, Any]:
        """Follow a person or duck (`person`, `duck`, `any`, or `off`).

        Uses `robot.follow` RPC when available on `robotd`, and falls back gracefully
        with guidance when running on older daemon versions (< v71).
        """
        clean = target.strip().lower()
        if clean not in {"person", "duck", "any", "off", "stop"}:
            return RobotResult(
                ok=False,
                output=f"Invalid follow target {target!r}. Choose: person, duck, any, or off.",
            ).to_dict()
        enabled = clean not in {"off", "stop"}

        if self.dry_run:
            msg = f"[dry-run] would set follow enabled={enabled} target={clean}"
            log.info(msg)
            return RobotResult(ok=True, output=msg, dry_run=True).to_dict()

        # Try native `robot.follow` JSON-RPC on robotd (supported on newer Microduck releases)
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.robot_socket), timeout=2.0
            )
            try:
                params = {"enabled": enabled} if not enabled else {"enabled": True, "target": clean}
                resp = await self._rpc_call(reader, writer, 1, "robot.follow", params)
                if "error" not in resp:
                    res_obj = resp.get("result") or {}
                    if res_obj.get("accepted", True):
                        return RobotResult(
                            ok=True,
                            output=f"Follow mode {'enabled for ' + clean if enabled else 'stopped'}.",
                        ).to_dict()
                    return RobotResult(
                        ok=False,
                        output=f"Follow refused: {res_obj.get('reason', 'unknown')}",
                    ).to_dict()
            finally:
                writer.close()
                await writer.wait_closed()
        except Exception as exc:
            log.debug("robot.follow RPC unavailable: %s", exc)

        # Fallback for older robotd (e.g. API v61 before native person follower):
        if not enabled:
            return await self.stop_walking()
        return {
            "ok": False,
            "needs_update": True,
            "output": (
                "Native continuous person-following requires a newer Microduck daemon (run `sudo robotctl update`). "
                "As a workaround right now, call `see()` to locate where the speaker is and call `walk()` toward them!"
            ),
        }

    async def get_vetbook(self) -> dict[str, Any]:
        """Read Microduck's lifetime stats (distance walked, hours, falls, records) via `robotctl vetbook --json`."""
        res = await self._run("vetbook", "--json")
        if res.ok and not res.dry_run:
            try:
                data = json.loads(res.output)
                # Keep the summary concise for the voice model (strip large per-servo arrays if present)
                summary = {
                    k: v
                    for k, v in data.items()
                    if k not in {"servos", "motors", "joint_history"}
                }
                return {"ok": True, "vetbook": summary, "dry_run": False}
            except json.JSONDecodeError:
                pass
        return res.to_dict()

    async def set_chorale(self, active: bool = True, piece: int | None = None) -> dict[str, Any]:
        """Start or stop multi-duck chorale (`robotctl chorale`)."""
        args = ["chorale"]
        if not active:
            args.append("--off")
        elif piece is not None:
            args.extend(["--piece", str(int(piece))])
        res = await self._run(*args)
        return res.to_dict()

    async def list_skills(self) -> dict[str, Any]:
        """List installed policies/skills via `robotctl policy list`."""
        res = await self._run("policy", "list")
        return res.to_dict()

    async def get_health(self) -> dict[str, Any]:
        """Read battery, temperature, and daemon health via `robotctl health --json`."""
        res = await self._run("health", "--json")
        if res.ok and not res.dry_run:
            try:
                return {"ok": True, "health": json.loads(res.output), "dry_run": False}
            except json.JSONDecodeError:
                pass
        return res.to_dict()

    async def dispatch_tool(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Dispatch a Gemini Live function call to the matching robot method."""
        args = args or {}
        if name == "quack":
            return await self.quack()
        if name == "sit_or_stand":
            return await self.sit_or_stand()
        if name == "do_action":
            return await self.do_action(str(args.get("name", "")))
        if name == "look":
            return await self.look(str(args.get("direction", "ahead")))
        if name == "set_flashlight":
            return await self.set_flashlight(
                state=str(args.get("state", "on")),
                color=args.get("color"),
            )
        if name == "wake_up":
            return await self.wake_up()
        if name == "relax_motors":
            return await self.relax_motors()
        if name == "walk":
            return await self.walk(
                direction=str(args.get("direction", "forward")),
                duration=args.get("duration", 1.5),
                speed=args.get("speed", 1.0),
            )
        if name == "stop_walking":
            return await self.stop_walking()
        if name == "set_autonomous":
            return await self.set_autonomous(bool(args.get("enabled", True)))
        if name == "follow":
            return await self.follow(str(args.get("target", "person")))
        if name == "get_vetbook":
            return await self.get_vetbook()
        if name == "list_skills":
            return await self.list_skills()
        if name == "get_robot_health":
            return await self.get_health()
        return {"ok": False, "output": f"Unknown tool: {name}"}

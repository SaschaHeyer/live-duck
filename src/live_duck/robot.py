"""Microduck robot control via `robotctl` with automatic dry-run fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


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

    def __init__(self, dry_run: bool | None = None, timeout: float = 10.0) -> None:
        self._robotctl = shutil.which("robotctl")
        if dry_run is None:
            self.dry_run = self._robotctl is None
        else:
            self.dry_run = dry_run
        self.timeout = timeout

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
        if name == "list_skills":
            return await self.list_skills()
        if name == "get_robot_health":
            return await self.get_health()
        return {"ok": False, "output": f"Unknown tool: {name}"}

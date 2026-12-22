"""Hide-and-Seek ("Verstecken spielen") game engine for Microduck.

Combines:
- `tofd` (`/run/tofd/tof.sock`) 8x8 depth stream for obstacle-safe wandering
- `mediad` (`/run/mediad/media.sock`) RK3566 NPU person detector (`media.detect`)
- `robotd` (`/run/robotd.sock`) head scanning, turning, walking, LEDs & emotions
- Callbacks into `LiveDuckSession` so Gemini Live counts down, calls out playfully,
  uses its 1 fps vision to distinguish the real hider (e.g. Jacob) from bystanders
  (e.g. Papa), and celebrates when found!
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from live_duck.robot import MicroduckController

log = logging.getLogger(__name__)

DEFAULT_TOF_SOCKET = "/run/tofd/tof.sock"
DEFAULT_MEDIA_SOCKET = "/run/mediad/media.sock"

# Valid VL53L5CX status codes (5 = valid, 9 = valid wrap-around)
_VALID_TOF_STATUS = {5, 9}


@dataclass
class PersonSighting:
    score: float
    ray_x: float  # negative = left, positive = right (camera upright ray)
    ray_y: float
    clipped: bool
    timestamp: float


def compute_front_distance_mm(frame: dict[str, Any]) -> int | None:
    """Return a robust forward obstacle distance (mm) from the center of an 8x8 TofFrame.

    Uses the 20th-percentile valid reading in the middle rows/cols so a single stray
    pixel does not false-trigger while walls/furniture ahead are reliably caught.
    """
    rows = int(frame.get("rows", 0))
    cols = int(frame.get("cols", 0))
    dists = frame.get("distance_mm") or []
    statuses = frame.get("status") or []
    if rows <= 0 or cols <= 0 or len(dists) < rows * cols:
        return None

    r0 = max(0, rows // 4)
    r1 = min(rows, rows - rows // 4)
    c0 = max(0, cols // 4)
    c1 = min(cols, cols - cols // 4)

    valid: list[int] = []
    for r in range(r0, r1):
        for c in range(c0, c1):
            idx = r * cols + c
            d = int(dists[idx])
            st = int(statuses[idx]) if idx < len(statuses) else 5
            if d > 20 and (not statuses or st in _VALID_TOF_STATUS):
                valid.append(d)

    if not valid:
        return None
    valid.sort()
    p20_idx = max(0, int(len(valid) * 0.2) - 1)
    return valid[p20_idx]


def extract_best_person(objects_seen: dict[str, Any], min_score: float = 0.45) -> PersonSighting | None:
    """Return the strongest non-duck person detection from a `media.detections` payload."""
    objects = objects_seen.get("objects") or []
    best: PersonSighting | None = None
    now = time.monotonic()
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if obj.get("label") != "person":
            continue
        score = float(obj.get("score", 0.0))
        if score < min_score:
            continue
        ray = obj.get("ray") or [0.0, 0.0]
        rx = float(ray[0]) if len(ray) >= 1 else 0.0
        ry = float(ray[1]) if len(ray) >= 2 else 0.0
        cand = PersonSighting(
            score=score,
            ray_x=rx,
            ray_y=ry,
            clipped=bool(obj.get("clipped", False)),
            timestamp=now,
        )
        if best is None or cand.score > best.score:
            best = cand
    return best


class HideAndSeekGame:
    """Async background controller for Hide-and-Seek ("Verstecken spielen")."""

    def __init__(
        self,
        robot: MicroduckController,
        notify_gemini: Callable[[str], Awaitable[None]],
        tof_socket: str = DEFAULT_TOF_SOCKET,
        media_socket: str = DEFAULT_MEDIA_SOCKET,
        obstacle_mm: int = 420,
        max_seek_sec: float = 120.0,
    ) -> None:
        self.robot = robot
        self.notify_gemini = notify_gemini
        self.tof_socket = tof_socket
        self.media_socket = media_socket
        self.obstacle_mm = obstacle_mm
        self.max_seek_sec = max_seek_sec

        self.state: str = "idle"  # idle | counting | seeking | checking_person | found
        self.hider_name: str = "Jacob"
        self._task: asyncio.Task[Any] | None = None
        self._tof_task: asyncio.Task[Any] | None = None
        self._detect_task: asyncio.Task[Any] | None = None
        self._resume_event = asyncio.Event()
        self._ignore_until: float = 0.0

        self.front_distance_mm: int | None = None
        self.last_tof_ts: float = 0.0
        self.latest_person: PersonSighting | None = None

    @property
    def is_active(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self, hider_name: str = "Jacob", countdown_seconds: int = 12) -> dict[str, Any]:
        """Start a new Hide-and-Seek round."""
        await self.stop(restore_led=False)
        self.hider_name = (hider_name or "Jacob").strip() or "Jacob"
        countdown = max(5, min(30, int(countdown_seconds)))
        self.state = "counting"
        self.latest_person = None
        self._ignore_until = 0.0
        self._resume_event.clear()

        # Immediate visual cue: yellow LED + look down so the duck does not peek
        await self.robot.set_flashlight("on", "yellow")
        await self.robot.look("down")

        self._task = asyncio.create_task(
            self._run_game(countdown), name="hide-and-seek-game"
        )
        return {
            "ok": True,
            "state": "counting",
            "hider": self.hider_name,
            "countdown_seconds": countdown,
            "message": (
                f"Hide-and-seek started for {self.hider_name}! You are now looking down with a yellow LED. "
                f"Count out loud slowly up to {countdown} right now so {self.hider_name} has time to hide, "
                "then say you are coming to find them!"
            ),
        }

    async def keep_searching(self) -> dict[str, Any]:
        """Tell the game engine the spotted person is NOT the hider (e.g. Papa) — turn away and keep hunting!"""
        if not self.is_active:
            return {"ok": False, "output": "No hide-and-seek game is currently running."}
        self.latest_person = None
        # Ignore detections for 6s while turning away from the bystander
        self._ignore_until = time.monotonic() + 6.0
        self.state = "seeking"
        self._resume_event.set()
        return {
            "ok": True,
            "state": "seeking",
            "message": f"Okay, turning away and continuing to search for {self.hider_name}!",
        }

    async def found_hider(self) -> dict[str, Any]:
        """Celebrate finding the hider and finish the round!"""
        self.state = "found"
        await self.stop(restore_led=False)
        await self.robot.stop_walking()
        await self.robot.set_flashlight("on", "green")
        await self.robot.do_action("excited")
        await self.robot.quack()
        # Restore listening magenta LED after celebration
        asyncio.create_task(self._restore_led_delayed(3.0))
        return {
            "ok": True,
            "state": "found",
            "hider": self.hider_name,
            "message": f"Celebrated finding {self.hider_name} with green LED, excited dance, and quack!",
        }

    async def _restore_led_delayed(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            await self.robot.set_flashlight("on", "magenta")
        except Exception:
            pass

    async def stop(self, restore_led: bool = True) -> dict[str, Any]:
        """Stop any running Hide-and-Seek game cleanly."""
        for task in (self._task, self._tof_task, self._detect_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._task, self._tof_task, self._detect_task):
            if task is not None:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._task = None
        self._tof_task = None
        self._detect_task = None
        self.state = "idle"
        self.latest_person = None
        await self.robot.stop_walking()
        if restore_led:
            await self.robot.set_flashlight("on", "magenta")
        return {"ok": True, "state": "idle", "output": "Hide-and-seek stopped."}

    async def _tof_reader_loop(self) -> None:
        """Subscribe to `/run/tofd/tof.sock` (`tof.stream`) and track forward obstacle distance."""
        if self.robot.dry_run:
            return
        while True:
            writer: asyncio.StreamWriter | None = None
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(self.tof_socket), timeout=2.0
                )
                req = {"jsonrpc": "2.0", "id": 1, "method": "tof.stream", "params": {}}
                writer.write((json.dumps(req) + "\n").encode("utf-8"))
                await writer.drain()
                while True:
                    line = await reader.readline()
                    if not line:
                        break
                    msg = json.loads(line.decode("utf-8", errors="replace"))
                    params = msg.get("params")
                    if isinstance(params, dict) and "distance_mm" in params:
                        dist = compute_front_distance_mm(params)
                        if dist is not None:
                            self.front_distance_mm = dist
                            self.last_tof_ts = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("ToF stream unavailable (%s); retrying", exc)
                await asyncio.sleep(2.0)
            finally:
                if writer is not None:
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:
                        pass

    async def _detect_reader_loop(self) -> None:
        """Subscribe to `/run/mediad/media.sock` (`media.detect`) for NPU person detections."""
        if self.robot.dry_run:
            return
        while True:
            writer: asyncio.StreamWriter | None = None
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(self.media_socket), timeout=2.0
                )
                req = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "media.detect",
                    "params": {
                        "detectors": ["person", "duck"],
                        "search_hz": 3.0,
                        "track_hz": 6.0,
                    },
                }
                writer.write((json.dumps(req) + "\n").encode("utf-8"))
                await writer.drain()
                while True:
                    line = await reader.readline()
                    if not line:
                        break
                    msg = json.loads(line.decode("utf-8", errors="replace"))
                    params = msg.get("params")
                    if isinstance(params, dict) and "objects" in params:
                        if time.monotonic() < self._ignore_until:
                            continue
                        person = extract_best_person(params)
                        if person is not None:
                            self.latest_person = person
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("NPU person detector stream unavailable (%s); retrying", exc)
                await asyncio.sleep(2.0)
            finally:
                if writer is not None:
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:
                        pass

    def _has_fresh_obstacle(self) -> bool:
        if self.front_distance_mm is None:
            return False
        if (time.monotonic() - self.last_tof_ts) > 1.5:
            return False
        return self.front_distance_mm < self.obstacle_mm

    def _has_fresh_person(self) -> PersonSighting | None:
        p = self.latest_person
        if p is None:
            return None
        if time.monotonic() < self._ignore_until:
            return None
        if (time.monotonic() - p.timestamp) > 1.5:
            return None
        return p

    async def _handle_person_sighting(self, person: PersonSighting) -> bool:
        """Pause, face the spotted person, and ask Gemini Live to confirm if it's the hider.

        Returns True if the game should keep searching, False if cancelled/found.
        """
        self.state = "checking_person"
        self._resume_event.clear()
        await self.robot.stop_walking()
        await self.robot.set_flashlight("on", "magenta")

        # Turn slightly toward the person if off-center
        if person.ray_x < -0.18:
            await self.robot.walk("turn_left", duration=0.55, speed=0.9)
        elif person.ray_x > 0.18:
            await self.robot.walk("turn_right", duration=0.55, speed=0.9)
        await self.robot.look("up")

        log.info(
            "Hide & Seek spotted person (score=%.2f, ray_x=%.2f); asking Gemini to verify %s",
            person.score,
            person.ray_x,
            self.hider_name,
        )
        await self.notify_gemini(
            f"[Hide & Seek: Your NPU person detector just spotted someone right in front of you "
            f"(confidence {person.score:.2f})! Look at your live camera right now: "
            f"if it is {self.hider_name} (the hider), immediately call `found_hider()` and shout that you found them! "
            f"If it is just a bystander like Papa watching, call `keep_searching()` and joke playfully that you will keep hunting for {self.hider_name}!]"
        )

        # Wait up to 10s for Gemini to call `found_hider()` or `keep_searching()`
        try:
            await asyncio.wait_for(self._resume_event.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            # If Gemini didn't explicitly decide within 10s, resume searching with a short cooldown
            self._ignore_until = time.monotonic() + 5.0
            self.latest_person = None
            self.state = "seeking"

        if self.state != "seeking":
            return False

        # Turn ~120 degrees away from the bystander before continuing search
        await self.robot.set_flashlight("on", "cyan")
        await self.robot.look("ahead")
        turn_dir = random.choice(["turn_left", "turn_right"])
        await self.robot.walk(turn_dir, duration=1.8, speed=1.1)
        return True

    async def _run_game(self, countdown_seconds: int) -> None:
        try:
            # 1. Countdown phase — stay still, look down
            await asyncio.sleep(countdown_seconds)

            # 2. Begin seeking!
            self.state = "seeking"
            await self.robot.set_flashlight("on", "cyan")
            await self.robot.look("ahead")
            await self.robot.quack()

            self._tof_task = asyncio.create_task(self._tof_reader_loop(), name="hide-seek-tof")
            self._detect_task = asyncio.create_task(self._detect_reader_loop(), name="hide-seek-detect")

            await self.notify_gemini(
                f"[Hide & Seek: Countdown finished! You are now actively walking around the room "
                f"searching for {self.hider_name} with your cyan searchlight LED on. "
                f"Call out playfully that you are coming to find {self.hider_name}!]"
            )

            seek_start = time.monotonic()
            last_callout = seek_start
            turn_bias = random.choice(["turn_left", "turn_right"])

            while (time.monotonic() - seek_start) < self.max_seek_sec and self.state == "seeking":
                # A. Head-scan sweep so NPU + 1 fps Gemini vision inspect corners
                for gaze in ("left", "ahead", "right", "up"):
                    if self.state != "seeking":
                        return
                    await self.robot.look(gaze)
                    await asyncio.sleep(0.85)
                    person = self._has_fresh_person()
                    if person is not None:
                        keep_going = await self._handle_person_sighting(person)
                        if not keep_going:
                            return
                        break

                if self.state != "seeking":
                    return
                await self.robot.look("ahead")

                # B. Obstacle-aware movement step
                if self._has_fresh_obstacle():
                    log.info(
                        "Hide & Seek obstacle at %d mm — turning %s",
                        self.front_distance_mm,
                        turn_bias,
                    )
                    await self.robot.walk(turn_bias, duration=random.uniform(1.1, 1.8), speed=1.0)
                    # Occasionally flip turn direction so we explore the whole room
                    if random.random() < 0.35:
                        turn_bias = "turn_right" if turn_bias == "turn_left" else "turn_left"
                else:
                    # Walk forward in short guarded steps, stopping immediately if obstacle or person appears
                    for _ in range(2):
                        if self.state != "seeking":
                            return
                        if self._has_fresh_obstacle():
                            await self.robot.walk(turn_bias, duration=1.3, speed=1.0)
                            break
                        person = self._has_fresh_person()
                        if person is not None:
                            keep_going = await self._handle_person_sighting(person)
                            if not keep_going:
                                return
                            break
                        res = await self.robot.walk("forward", duration=0.9, speed=0.95)
                        if not res.get("ok"):
                            log.warning("Hide & Seek walk refused: %s", res.get("output"))
                            await self.notify_gemini(
                                f"[Hide & Seek: I tried to walk while searching for {self.hider_name} "
                                f"but my motors refused ({res.get('output')}). Ask to stand up or press Start!]"
                            )
                            await asyncio.sleep(3.0)
                            break

                # C. Playful callout every ~18 seconds while hunting
                now = time.monotonic()
                if now - last_callout >= 18.0 and self.state == "seeking":
                    last_callout = now
                    await self.notify_gemini(
                        f"[Hide & Seek: Still hunting for {self.hider_name} around the room — "
                        "say a short, playful 1-sentence callout like asking where they are hiding!]"
                    )

            # Time ran out cleanly
            if self.state == "seeking":
                self.state = "idle"
                await self.robot.stop_walking()
                await self.robot.set_flashlight("on", "magenta")
                await self.notify_gemini(
                    f"[Hide & Seek: Search time is up! Laugh and admit {self.hider_name} found an awesome hiding spot and ask where they were hiding!]"
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Hide-and-seek loop error")
        finally:
            for t in (self._tof_task, self._detect_task):
                if t is not None and not t.done():
                    t.cancel()
            await self.robot.stop_walking()

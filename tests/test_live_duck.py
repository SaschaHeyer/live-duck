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

    res_unknown = asyncio.run(ctrl.dispatch_tool("nonexistent", {}))
    assert res_unknown["ok"] is False


def test_build_robot_tools():
    tools = build_robot_tools()
    assert len(tools) == 1
    names = {fd.name for fd in tools[0].function_declarations}
    assert names == {"quack", "do_action", "list_skills", "get_robot_health"}


def test_cli_parse_args():
    args = parse_args(["--voice", "Aoede", "--no-half-duplex", "--input-device", "2"])
    assert args.voice == "Aoede"
    assert args.half_duplex is False
    assert args.input_device == "2"

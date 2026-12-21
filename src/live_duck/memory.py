"""Lightweight persistent memory store for Microduck (general + per-person)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(os.environ.get("LIVE_DUCK_DIR", Path.home() / ".live-duck"))
DEFAULT_MEMORY_PATH = DEFAULT_DATA_DIR / "memory.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    """JSON-backed persistent memory for facts about the world and specific people."""

    def __init__(self, path: Path | str = DEFAULT_MEMORY_PATH) -> None:
        self.path = Path(path)
        self._data: dict[str, Any] = {"next_id": 1, "general": [], "people": {}}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = {
                    "next_id": int(raw.get("next_id", 1)),
                    "general": list(raw.get("general", [])),
                    "people": dict(raw.get("people", {})),
                }
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def _normalize_person(self, person: str | None) -> str | None:
        if not person:
            return None
        cleaned = person.strip()
        if not cleaned:
            return None
        # Match existing casing if already known
        for existing in self._data["people"]:
            if existing.lower() == cleaned.lower():
                return existing
        return cleaned

    def remember(self, fact: str, person: str | None = None) -> dict[str, Any]:
        text = fact.strip()
        if not text:
            return {"ok": False, "error": "Empty fact."}

        key = self._normalize_person(person)
        bucket = self._data["people"].setdefault(key, []) if key else self._data["general"]

        # Deduplicate case-insensitively
        for item in bucket:
            if item["text"].strip().lower() == text.lower():
                return {"ok": True, "duplicate": True, "entry": item, "person": key}

        entry = {
            "id": self._data["next_id"],
            "text": text,
            "created_at": _now_iso(),
        }
        self._data["next_id"] += 1
        bucket.append(entry)
        self.save()
        return {"ok": True, "duplicate": False, "entry": entry, "person": key}

    def forget(self, query: str, person: str | None = None) -> dict[str, Any]:
        q = query.strip().lower()
        if not q:
            return {"ok": False, "removed": 0}

        removed = 0
        key = self._normalize_person(person)

        def _filter(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            nonlocal removed
            kept = []
            for item in items:
                if q == str(item.get("id", "")) or q in item.get("text", "").lower():
                    removed += 1
                else:
                    kept.append(item)
            return kept

        if key:
            if key in self._data["people"]:
                self._data["people"][key] = _filter(self._data["people"][key])
                if not self._data["people"][key]:
                    del self._data["people"][key]
        else:
            self._data["general"] = _filter(self._data["general"])
            for p_name in list(self._data["people"]):
                self._data["people"][p_name] = _filter(self._data["people"][p_name])
                if not self._data["people"][p_name]:
                    del self._data["people"][p_name]

        if removed:
            self.save()
        return {"ok": True, "removed": removed}

    def recall(
        self,
        query: str | None = None,
        person: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        q = query.strip().lower() if query else None
        key = self._normalize_person(person)

        results: list[dict[str, Any]] = []
        if key:
            for item in self._data["people"].get(key, []):
                if not q or q in item["text"].lower():
                    results.append({**item, "person": key})
        else:
            for item in self._data["general"]:
                if not q or q in item["text"].lower():
                    results.append({**item, "person": None})
            for p_name, items in self._data["people"].items():
                for item in items:
                    if not q or q in item["text"].lower() or q in p_name.lower():
                        results.append({**item, "person": p_name})

        return results[-limit:]

    def clear(self) -> None:
        self._data = {"next_id": 1, "general": [], "people": {}}
        self.save()

    def summary_for_person(self, person: str, limit: int = 8) -> str:
        key = self._normalize_person(person)
        if not key or key not in self._data["people"]:
            return ""
        items = self._data["people"][key][-limit:]
        if not items:
            return ""
        return "; ".join(item["text"] for item in items)

    def summary_for_prompt(self, max_general: int = 12, max_per_person: int = 6) -> str:
        lines: list[str] = []
        general = self._data["general"][-max_general:]
        if general:
            lines.append("General memories:")
            for item in general:
                lines.append(f"- {item['text']}")
        for p_name, items in self._data["people"].items():
            recent = items[-max_per_person:]
            if recent:
                lines.append(f"Memories about {p_name}:")
                for item in recent:
                    lines.append(f"- {item['text']}")
        return "\n".join(lines)

    def format_all(self) -> str:
        summary = self.summary_for_prompt(max_general=100, max_per_person=100)
        return summary or "(No memories saved yet.)"

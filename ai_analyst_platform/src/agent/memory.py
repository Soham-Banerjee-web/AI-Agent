"""
Agent Memory
------------
Two memory tiers:
  1. ConversationMemory – rolling window of recent messages (short-term)
  2. EpisodicMemory     – persisted key findings across sessions (long-term)

Usage:
    mem = ConversationMemory(max_turns=10)
    mem.add_user("What is the trend in Q3?")
    mem.add_assistant("Revenue declined 12% QoQ.")
    history = mem.get_history()      # list of {"role":..., "content":...}

    episodic = EpisodicMemory("data/memory.json")
    episodic.store("Q3 revenue finding", "Revenue declined 12% QoQ across all regions.")
    past = episodic.recall("Q3 revenue")
"""

import json
import os
import time
import logging
from pathlib import Path
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Short-term: conversation window
# ---------------------------------------------------------------------------

@dataclass
class ConversationMemory:
    """
    Rolling window conversation history compatible with Anthropic messages API.
    Automatically trims to *max_turns* exchanges (each exchange = 1 user + 1 assistant).
    """
    max_turns: int = 10
    _history: list = field(default_factory=list)

    def add_user(self, content: str):
        self._history.append({"role": "user", "content": content})
        self._trim()

    def add_assistant(self, content: str):
        self._history.append({"role": "assistant", "content": content})
        self._trim()

    def get_history(self) -> list:
        """Return history suitable for the Anthropic messages parameter."""
        return list(self._history)

    def clear(self):
        self._history.clear()

    def _trim(self):
        # Keep at most max_turns pairs (2 * max_turns messages)
        max_msgs = self.max_turns * 2
        if len(self._history) > max_msgs:
            self._history = self._history[-max_msgs:]

    def __len__(self) -> int:
        return len(self._history)

    def summary_str(self) -> str:
        lines = []
        for msg in self._history:
            role = msg["role"].upper()
            content = str(msg["content"])[:80]
            lines.append(f"[{role}] {content}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Long-term: episodic / persistent memory
# ---------------------------------------------------------------------------

@dataclass
class EpisodicMemory:
    """
    JSON-backed persistent memory for important findings across sessions.
    Each entry has a key, value, and timestamp.
    """
    path: str = "data/memory.json"
    _entries: dict = field(default_factory=dict)

    def __post_init__(self):
        self._load()

    def store(self, key: str, value: str):
        """Persist a key-value finding."""
        self._entries[key] = {"value": value, "timestamp": time.time()}
        self._save()
        logger.debug(f"Stored memory: {key}")

    def recall(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Return entries whose key contains any word from the query.
        Simple keyword match — not semantic (use retriever for that).
        """
        words = set(query.lower().split())
        matches = []
        for key, entry in self._entries.items():
            if any(w in key.lower() for w in words):
                matches.append({"key": key, **entry})
        matches.sort(key=lambda x: x["timestamp"], reverse=True)
        return matches[:top_k]

    def all_keys(self) -> list[str]:
        return list(self._entries.keys())

    def delete(self, key: str):
        self._entries.pop(key, None)
        self._save()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self._entries, f, indent=2)

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    self._entries = json.load(f)
                logger.info(f"Loaded {len(self._entries)} memory entries from {self.path}")
            except json.JSONDecodeError:
                logger.warning("Corrupt memory file; starting fresh.")
                self._entries = {}
        else:
            self._entries = {}

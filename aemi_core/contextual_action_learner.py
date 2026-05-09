from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict
import json
from pathlib import Path
import random


@dataclass
class ActionStats:
    value: float = 0.0
    count: int = 0


@dataclass
class ContextualActionLearner:
    epsilon: float = 0.10
    storage_path: str = "data/learning/contextual_policy.json"
    q_table: dict = field(default_factory=lambda: defaultdict(dict))

    def __post_init__(self):
        self.storage = Path(self.storage_path)
        self.storage.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def choose(self, state_key: str, candidate_actions: list[str]) -> str:
        if not candidate_actions:
            raise ValueError("candidate_actions cannot be empty")

        # ensure entries exist
        for action in candidate_actions:
            self._ensure_entry(state_key, action)

        # explore
        if random.random() < self.epsilon:
            return random.choice(candidate_actions)

        # exploit
        best_action = max(
            candidate_actions,
            key=lambda a: self.q_table[state_key][a]["value"]
        )
        return best_action

    def update(self, state_key: str, action: str, reward: float) -> None:
        self._ensure_entry(state_key, action)
        entry = self.q_table[state_key][action]
        entry["count"] += 1
        n = entry["count"]
        entry["value"] = entry["value"] + (reward - entry["value"]) / n
        self._save()

    def get_state_stats(self, state_key: str) -> dict:
        return self.q_table.get(state_key, {})

    def _ensure_entry(self, state_key: str, action: str) -> None:
        if action not in self.q_table[state_key]:
            self.q_table[state_key][action] = {"value": 0.0, "count": 0}

    def _load(self) -> None:
        if not self.storage.exists():
            return
        try:
            data = json.loads(self.storage.read_text(encoding="utf-8"))
            self.q_table = defaultdict(dict, data)
        except Exception:
            self.q_table = defaultdict(dict)

    def _save(self) -> None:
        try:
            self.storage.write_text(
                json.dumps(self.q_table, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


class ContextualActionLearner:
    """
    Contextual bandit learner for AEMI.

    Learns expected reward for:
        (state_key, action) -> value

    Uses incremental mean updates and epsilon-greedy exploration.
    """

    def __init__(
        self,
        epsilon: float = 0.10,
        storage_path: str = "data/learning/contextual_policy.json",
    ):
        self.epsilon = float(epsilon)
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

        # state_key -> action -> {"count": int, "value": float}
        self.stats: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
        self._load()

    def _ensure_entry(self, state_key: str, action: str) -> None:
        if action not in self.stats[state_key]:
            self.stats[state_key][action] = {
                "count": 0,
                "value": 0.0,
            }

    def update(self, state_key: str, action: str, reward: float) -> None:
        self._ensure_entry(state_key, action)

        entry = self.stats[state_key][action]
        entry["count"] += 1

        n = entry["count"]
        old_value = float(entry["value"])
        new_value = old_value + (float(reward) - old_value) / n
        entry["value"] = new_value

        self._save()

    def get_action_score(self, state_key: str, action: str) -> float:
        return float(
            self.stats.get(state_key, {}).get(action, {}).get("value", 0.0)
        )

    def get_action_count(self, state_key: str, action: str) -> int:
        return int(
            self.stats.get(state_key, {}).get(action, {}).get("count", 0)
        )

    def get_state_stats(self, state_key: str) -> Dict[str, Dict[str, float]]:
        return self.stats.get(state_key, {})

    def choose(self, state_key: str, candidate_actions: List[str]) -> Optional[str]:
        if not candidate_actions:
            return None

        for action in candidate_actions:
            self._ensure_entry(state_key, action)

        # epsilon-greedy exploration
        if random.random() < self.epsilon:
            return random.choice(candidate_actions)

        return max(
            candidate_actions,
            key=lambda a: self.get_action_score(state_key, a)
        )

    def _save(self) -> None:
        try:
            serializable = {k: v for k, v in self.stats.items()}
            self.storage_path.write_text(
                json.dumps(serializable, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[ContextualActionLearner] save failed: {exc}")

    def _load(self) -> None:
        if not self.storage_path.exists():
            return

        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.stats = defaultdict(dict, data)
        except Exception as exc:
            print(f"[ContextualActionLearner] load failed: {exc}")
            self.stats = defaultdict(dict)
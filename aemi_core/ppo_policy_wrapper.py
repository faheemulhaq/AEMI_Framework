from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from aemi_core.state_encoder import get_action_vocab


@dataclass(frozen=True)
class PPOActionResult:
    action: str
    action_index: int
    confidence: float
    source: str
    fallback_used: bool = False
    reason: str = ""


class PPOPolicyWrapper:
    """
    Thin adapter around a trained PPO policy.

    Responsibilities:
    - load a trained PPO checkpoint
    - map discrete action indices <-> action names
    - predict action from encoded numeric state
    - respect candidate action constraints
    - fail safely and fall back to existing controller
    """

    def __init__(
        self,
        model_path: str = "artifacts/ppo/aemi_ppo.zip",
        action_space: Optional[List[str]] = None,
        deterministic: bool = True,
        enabled: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.deterministic = bool(deterministic)
        self.enabled = bool(enabled)

        self.action_space = action_space or get_action_vocab()

        self.model = None
        self.available = False
        self.last_error: Optional[str] = None

        self._action_to_index = {name: i for i, name in enumerate(self.action_space)}
        self._try_load()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _try_load(self) -> None:
        if not self.enabled:
            self.available = False
            self.last_error = "ppo_disabled"
            print("[PPOPolicyWrapper] PPO disabled.")
            return

        if not self.model_path.exists():
            self.available = False
            self.last_error = f"model_not_found:{self.model_path}"
            print(f"[PPOPolicyWrapper] model not found: {self.model_path}")
            return

        try:
            from stable_baselines3 import PPO

            self.model = PPO.load(str(self.model_path))

            try:
                n_actions = int(self.model.action_space.n)
                if n_actions != len(self.action_space):
                    raise ValueError(
                        f"PPO action size mismatch: model={n_actions}, wrapper={len(self.action_space)}"
                    )
            except Exception as exc:
                self.model = None
                self.available = False
                self.last_error = f"invalid_action_space:{exc}"
                print(f"[PPOPolicyWrapper] failed action-space validation: {exc}")
                return

            self.available = True
            self.last_error = None
            print(f"[PPOPolicyWrapper] PPO model loaded from: {self.model_path}")

        except Exception as exc:
            self.model = None
            self.available = False
            self.last_error = str(exc)
            print(f"[PPOPolicyWrapper] failed to load PPO model: {exc}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reload(self) -> None:
        self.model = None
        self.available = False
        self.last_error = None
        self._try_load()

    def choose_action(
        self,
        state_vector: np.ndarray,
        candidate_actions: Optional[List[str]] = None,
    ) -> str:
        result = self.predict_action(state_vector, candidate_actions=candidate_actions)
        return result.action

    def predict_action(
        self,
        state_vector: np.ndarray,
        candidate_actions: Optional[List[str]] = None,
    ) -> PPOActionResult:
        candidate_actions = candidate_actions or self.action_space

        if not self.available or self.model is None:
            fallback = self._fallback_action(candidate_actions)
            return PPOActionResult(
                action=fallback,
                action_index=self._action_to_index.get(fallback, -1),
                confidence=0.0,
                source="fallback",
                fallback_used=True,
                reason=self.last_error or "ppo_unavailable",
            )

        try:
            obs = self._prepare_observation(state_vector)

            probs = self._get_action_probs(obs)
            if probs is None or len(probs) != len(self.action_space):
                fallback = self._fallback_action(candidate_actions)
                return PPOActionResult(
                    action=fallback,
                    action_index=self._action_to_index.get(fallback, -1),
                    confidence=0.0,
                    source="fallback",
                    fallback_used=True,
                    reason="ppo_probs_unavailable",
                )

            masked_index = self._select_best_allowed_action(probs, candidate_actions)
            if masked_index is None:
                fallback = self._fallback_action(candidate_actions)
                return PPOActionResult(
                    action=fallback,
                    action_index=self._action_to_index.get(fallback, -1),
                    confidence=0.0,
                    source="fallback",
                    fallback_used=True,
                    reason="no_allowed_candidate_action",
                )

            chosen_action = self.action_space[masked_index]
            confidence = max(0.0, min(1.0, float(probs[masked_index])))

            return PPOActionResult(
                action=chosen_action,
                action_index=masked_index,
                confidence=confidence,
                source="ppo",
                fallback_used=False,
                reason="masked_policy_selection",
            )

        except Exception as exc:
            self.last_error = str(exc)
            print(f"[PPO DEBUG] predict error: {exc}")

            fallback = self._fallback_action(candidate_actions)
            return PPOActionResult(
                action=fallback,
                action_index=self._action_to_index.get(fallback, -1),
                confidence=0.0,
                source="fallback",
                fallback_used=True,
                reason=f"ppo_predict_error:{exc}",
            )

    def get_runtime_stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "available": self.available,
            "model_path": str(self.model_path),
            "action_space_size": len(self.action_space),
            "deterministic": self.deterministic,
            "last_error": self.last_error,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _prepare_observation(self, state_vector: np.ndarray) -> np.ndarray:
        obs = np.asarray(state_vector, dtype=np.float32).reshape(1, -1)
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return obs

    def _get_action_probs(self, obs: np.ndarray) -> Optional[np.ndarray]:
        try:
            policy = self.model.policy
            obs_tensor, _ = policy.obs_to_tensor(obs)
            distribution = policy.get_distribution(obs_tensor)
            probs = distribution.distribution.probs.detach().cpu().numpy().reshape(-1)
            return probs.astype(np.float32, copy=False)
        except Exception as exc:
            print(f"[PPO DEBUG] prob extraction failed: {exc}")
            return None

    def _select_best_allowed_action(
        self,
        probs: np.ndarray,
        candidate_actions: List[str],
    ) -> Optional[int]:
        allowed_indices = [
            self._action_to_index[action]
            for action in candidate_actions
            if action in self._action_to_index
        ]

        if not allowed_indices:
            return None

        best_idx = max(allowed_indices, key=lambda idx: float(probs[idx]))

        debug_pairs = [
            (self.action_space[idx], float(probs[idx]))
            for idx in allowed_indices
        ]
        debug_pairs = sorted(debug_pairs, key=lambda x: x[1], reverse=True)

        print(f"[PPO DEBUG] allowed action probs: {debug_pairs}")

        return int(best_idx)

    def _fallback_action(self, candidate_actions: List[str]) -> str:
        priority = [
            "safety_override",
            "stabilize",
            "comfort_support",
            "comfort_then_clarify",
            "validate_and_explore",
            "relationship_guidance",
            "goal_clarification",
            "structured_guidance",
            "retrieve",
            "clarify",
            "validate",
            "ground",
            "encourage",
            "plan",
            "social_reply",
        ]

        for action in priority:
            if action in candidate_actions:
                return action

        return candidate_actions[0] if candidate_actions else "clarify"
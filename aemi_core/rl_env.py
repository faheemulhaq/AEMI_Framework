from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from aemi_core.state_encoder import (
    encode_state,
    get_action_vocab,
    get_state_dim,
)
from aemi_core.reward_model import compute_turn_reward


class AEMIEnv(gym.Env):
    """
    Reinforcement Learning Environment for AEMI

    Uses:
    - central action vocabulary
    - central state encoder
    - real reward model
    - simulated emotional interaction dynamics
    """

    metadata = {"render_modes": []}

    def __init__(self, seed: int = 42):
        super().__init__()

        self.seed_value = seed
        self.rng = np.random.default_rng(seed)

        # ---------------------------------------------------------
        # USE CENTRAL ACTION VOCAB
        # ---------------------------------------------------------
        self.actions = get_action_vocab()
        self.action_space = spaces.Discrete(len(self.actions))

        # ---------------------------------------------------------
        # USE CENTRAL STATE DIM
        # ---------------------------------------------------------
        self.state_dim = get_state_dim(include_last_action=True)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.state_dim,),
            dtype=np.float32,
        )

        self.prev_valence = 0.0
        self.prev_arousal = 0.0
        self.trend = 0.0
        self.last_action: str | None = None

        self.step_count = 0
        self.max_steps = 20

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0
        self.prev_valence = float(self.rng.uniform(-0.4, 0.4))
        self.prev_arousal = float(self.rng.uniform(0.2, 0.8))
        self.trend = 0.0
        self.last_action = None

        state = self._build_state()
        info = {}
        return state, info

    def step(self, action_idx: int):
        action = self.actions[action_idx]

        delta_valence, delta_arousal = self._simulate_user_response(action)

        current_valence = float(np.clip(self.prev_valence + delta_valence, -1.0, 1.0))
        current_arousal = float(np.clip(self.prev_arousal + delta_arousal, 0.0, 1.0))

        self.trend = current_valence - self.prev_valence

        reward = compute_turn_reward(
            prev_valence=self.prev_valence,
            prev_arousal=self.prev_arousal,
            current_valence=current_valence,
            current_arousal=current_arousal,
            user_replied=True,
        )

        self.prev_valence = current_valence
        self.prev_arousal = current_arousal
        self.last_action = action
        self.step_count += 1

        terminated = self.step_count >= self.max_steps
        truncated = False

        state = self._build_state()
        info = {
            "action_name": action,
            "valence": self.prev_valence,
            "arousal": self.prev_arousal,
            "trend": self.trend,
            "reward": float(reward),
        }

        return state, float(reward), terminated, truncated, info

    def _build_state(self):
        encoded = encode_state(
            emotion_probs={"neutral": 1.0},
            valence=self.prev_valence,
            arousal=self.prev_arousal,
            trend=self.trend,
            readiness=0.5,
            intent="general_support",
            active_mode="none",
            support_mass=0.5,
            modality_reliabilities={"text": 0.0, "voice": 0.0, "video": 0.0},
            last_action=self.last_action,
            include_last_action=True,
        )

        vec = encoded.vector.astype(np.float32, copy=False)

        # Safety check only; should already match exactly
        if vec.shape[0] != self.state_dim:
            raise ValueError(
                f"State dimension mismatch: encoded={vec.shape[0]}, expected={self.state_dim}"
            )

        return vec

    def _simulate_user_response(self, action: str):
        """
        Lightweight simulated emotional dynamics for PPO training.

        These should reflect broad behavioural tendencies, not hard truth.
        """

        if action in ["validate", "comfort_support", "comfort_then_clarify", "validate_and_explore"]:
            return +0.10, -0.05

        if action in ["encourage", "goal_clarification", "structured_guidance", "relationship_guidance"]:
            return +0.08, +0.02

        if action in ["ground", "stabilize"]:
            return +0.05, -0.10

        if action == "clarify":
            return +0.02, 0.00

        if action == "plan":
            return +0.06, -0.02

        if action == "retrieve":
            return 0.00, 0.00

        if action == "social_reply":
            return +0.02, 0.00

        if action == "safety_override":
            return +0.20, -0.20

        return -0.03, +0.037
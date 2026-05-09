from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json
import csv
import time

import numpy as np

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CallbackList
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv
except ImportError as exc:
    raise ImportError(
        "stable-baselines3 is required for PPO training. "
        "Install it with: pip install stable-baselines3"
    ) from exc

from aemi_core.rl_env import AEMIEnv


ARTIFACT_DIR = Path("artifacts/ppo")
MODEL_PATH = ARTIFACT_DIR / "aemi_ppo"
BEST_MODEL_DIR = ARTIFACT_DIR / "best_model"
FINAL_MODEL_PATH = ARTIFACT_DIR / "aemi_ppo_final"
TRAIN_LOG_CSV = ARTIFACT_DIR / "train_metrics.csv"
SUMMARY_JSON = ARTIFACT_DIR / "training_summary.json"


@dataclass
class PPOTrainConfig:
    total_timesteps: int = 120_000
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    eval_freq: int = 5_000
    n_eval_episodes: int = 10
    save_freq: int = 5_000
    seed: int = 42
    verbose: int = 1
    device: str = "auto"


class TrainMetricsCallback(BaseCallback):
    """
    Collects lightweight PPO training metrics to CSV so you can later
    build reward-convergence and learning-curve plots for the thesis.
    """

    def __init__(self, csv_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.rows: list[dict] = []
        self._last_dump_step = 0

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if self.csv_path.exists():
            self.csv_path.unlink()

    def _safe_get(self, key: str, default: float = 0.0) -> float:
        try:
            value = self.model.logger.name_to_value.get(key, default)
            if value is None:
                return float(default)
            return float(value)
        except Exception:
            return float(default)

    def _dump_rows(self) -> None:
        if not self.rows:
            return

        write_header = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "timesteps",
                    "fps",
                    "approx_kl",
                    "clip_fraction",
                    "entropy_loss",
                    "explained_variance",
                    "learning_rate",
                    "loss",
                    "policy_gradient_loss",
                    "value_loss",
                ],
            )
            if write_header:
                writer.writeheader()
            writer.writerows(self.rows)

        self.rows = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        row = {
            "timesteps": int(self.num_timesteps),
            "fps": self._safe_get("time/fps"),
            "approx_kl": self._safe_get("train/approx_kl"),
            "clip_fraction": self._safe_get("train/clip_fraction"),
            "entropy_loss": self._safe_get("train/entropy_loss"),
            "explained_variance": self._safe_get("train/explained_variance"),
            "learning_rate": self._safe_get("train/learning_rate"),
            "loss": self._safe_get("train/loss"),
            "policy_gradient_loss": self._safe_get("train/policy_gradient_loss"),
            "value_loss": self._safe_get("train/value_loss"),
        }
        self.rows.append(row)

        if self.num_timesteps - self._last_dump_step >= 5_000:
            self._dump_rows()
            self._last_dump_step = self.num_timesteps

    def _on_training_end(self) -> None:
        self._dump_rows()


class PeriodicSaveCallback(BaseCallback):
    def __init__(self, save_freq: int, save_prefix: Path, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = int(save_freq)
        self.save_prefix = save_prefix

    def _on_step(self) -> bool:
        if self.save_freq > 0 and self.num_timesteps > 0 and self.num_timesteps % self.save_freq == 0:
            save_path = self.save_prefix.parent / f"{self.save_prefix.name}_{self.num_timesteps}"
            self.model.save(str(save_path))
            if self.verbose:
                print(f"[ppo_train] checkpoint saved: {save_path}.zip")
        return True


def make_env(seed: int = 42):
    def _factory():
        env = AEMIEnv(seed=seed)
        env = Monitor(env)
        return env
    return _factory


def evaluate_model(model: PPO, n_episodes: int = 10, seed: int = 123) -> dict:
    rewards = []
    lengths = []

    for ep in range(n_episodes):
        env = AEMIEnv(seed=seed + ep)
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0.0
        ep_len = 0

        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(int(action))
            ep_reward += float(reward)
            ep_len += 1

        rewards.append(ep_reward)
        lengths.append(ep_len)

    rewards_arr = np.asarray(rewards, dtype=np.float32)
    lengths_arr = np.asarray(lengths, dtype=np.float32)

    return {
        "episodes": int(n_episodes),
        "mean_reward": float(np.mean(rewards_arr)) if rewards_arr.size else 0.0,
        "std_reward": float(np.std(rewards_arr)) if rewards_arr.size else 0.0,
        "min_reward": float(np.min(rewards_arr)) if rewards_arr.size else 0.0,
        "max_reward": float(np.max(rewards_arr)) if rewards_arr.size else 0.0,
        "mean_length": float(np.mean(lengths_arr)) if lengths_arr.size else 0.0,
        "raw_rewards": rewards,
        "raw_lengths": lengths,
    }


def train_ppo(config: Optional[PPOTrainConfig] = None) -> dict:
    config = config or PPOTrainConfig()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("[ppo_train] creating training environment...")
    train_env = DummyVecEnv([make_env(seed=config.seed)])
    eval_env = DummyVecEnv([make_env(seed=config.seed + 1000)])

    print("[ppo_train] building PPO model...")
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        verbose=config.verbose,
        seed=config.seed,
        device=config.device,
        tensorboard_log=str(ARTIFACT_DIR / "tensorboard"),
    )

    metrics_callback = TrainMetricsCallback(TRAIN_LOG_CSV, verbose=0)
    save_callback = PeriodicSaveCallback(
        save_freq=config.save_freq,
        save_prefix=ARTIFACT_DIR / "aemi_ppo_ckpt",
        verbose=1,
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(BEST_MODEL_DIR),
        log_path=str(ARTIFACT_DIR / "eval_logs"),
        eval_freq=config.eval_freq,
        n_eval_episodes=config.n_eval_episodes,
        deterministic=True,
        render=False,
        verbose=1,
    )

    callbacks = CallbackList([metrics_callback, save_callback, eval_callback])

    print("[ppo_train] training started...")
    t0 = time.time()
    model.learn(total_timesteps=config.total_timesteps, callback=callbacks, progress_bar=True)
    train_seconds = time.time() - t0

    print("[ppo_train] saving final model...")
    model.save(str(FINAL_MODEL_PATH))
    model.save(str(MODEL_PATH))

    print("[ppo_train] running final evaluation...")
    final_eval = evaluate_model(model, n_episodes=config.n_eval_episodes, seed=config.seed + 2000)

    best_model_zip = BEST_MODEL_DIR / "best_model.zip"
    best_eval = None
    if best_model_zip.exists():
        try:
            best_model = PPO.load(str(best_model_zip))
            best_eval = evaluate_model(best_model, n_episodes=config.n_eval_episodes, seed=config.seed + 3000)
        except Exception as exc:
            print(f"[ppo_train] warning: failed to evaluate best model: {exc}")

    summary = {
        "status": "completed",
        "train_seconds": float(train_seconds),
        "config": {
            "total_timesteps": config.total_timesteps,
            "learning_rate": config.learning_rate,
            "n_steps": config.n_steps,
            "batch_size": config.batch_size,
            "n_epochs": config.n_epochs,
            "gamma": config.gamma,
            "gae_lambda": config.gae_lambda,
            "clip_range": config.clip_range,
            "ent_coef": config.ent_coef,
            "vf_coef": config.vf_coef,
            "max_grad_norm": config.max_grad_norm,
            "eval_freq": config.eval_freq,
            "n_eval_episodes": config.n_eval_episodes,
            "save_freq": config.save_freq,
            "seed": config.seed,
            "device": config.device,
        },
        "artifacts": {
            "model_path": str(MODEL_PATH.with_suffix(".zip")),
            "final_model_path": str(FINAL_MODEL_PATH.with_suffix(".zip")),
            "best_model_path": str(best_model_zip),
            "train_metrics_csv": str(TRAIN_LOG_CSV),
            "summary_json": str(SUMMARY_JSON),
        },
        "final_eval": final_eval,
        "best_eval": best_eval,
    }

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[ppo_train] training completed.")
    print(json.dumps(summary["final_eval"], indent=2))
    return summary


if __name__ == "__main__":
    train_ppo()
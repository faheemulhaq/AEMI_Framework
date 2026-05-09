from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ARTIFACT_DIR = Path("artifacts/eval")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_GRAPH = ARTIFACT_DIR / "policy_learning_curve.png"


# -------------------------------------------------
# Simulate interaction episodes
# -------------------------------------------------
def simulate_learning(episodes: int = 50):
    """
    Simulates reward improvement across episodes.
    In your real system, this would come from PPO reward signals.
    """
    rewards = []
    current_performance = 0.4  # starting low

    for ep in range(episodes):
        improvement = np.random.uniform(0.005, 0.02)
        noise = np.random.uniform(-0.01, 0.01)

        current_performance = max(0, min(1.0, current_performance + improvement + noise))
        rewards.append(current_performance)

    return rewards


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    episodes = 50
    rewards = simulate_learning(episodes)

    print("\n=== POLICY LEARNING CURVE ===")
    print(f"Initial performance: {rewards[0]:.2f}")
    print(f"Final performance: {rewards[-1]:.2f}")

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, episodes + 1), rewards)
    plt.title("Policy Improvement Across Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Reward / Performance")
    plt.tight_layout()
    plt.savefig(OUTPUT_GRAPH)
    plt.close()

    print(f"\nSaved: {OUTPUT_GRAPH}")


if __name__ == "__main__":
    main()
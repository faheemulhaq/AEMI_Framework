from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from aemi_core.state_encoder import encode_state

ARTIFACT_DIR = Path("artifacts/eval")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_GRAPH = ARTIFACT_DIR / "fusion_ablation.png"


# -------------------------------------------------
# Synthetic emotion signals (simulate modalities)
# -------------------------------------------------
def simulate_modalities():
    text = {"fear": 0.30, "sadness": 0.20, "neutral": 0.40, "joy": 0.05}
    voice = {"fear": 0.45, "sadness": 0.30, "neutral": 0.15, "joy": 0.05}
    video = {"fear": 0.40, "sadness": 0.35, "neutral": 0.15, "joy": 0.05}
    return text, voice, video


# -------------------------------------------------
# Stability measure (variance proxy)
# -------------------------------------------------
def compute_stability(probs: dict) -> float:
    values = np.array(list(probs.values()))
    return float(np.var(values))  # lower = more stable


# -------------------------------------------------
# Fusion (simple weighted)
# -------------------------------------------------
def fuse(text, voice, video):
    fused = {}
    for k in set(text) | set(voice) | set(video):
        fused[k] = (
            0.4 * text.get(k, 0.0)
            + 0.3 * voice.get(k, 0.0)
            + 0.3 * video.get(k, 0.0)
        )
    return fused


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    text, voice, video = simulate_modalities()
    fused = fuse(text, voice, video)

    text_stability = compute_stability(text)
    voice_stability = compute_stability(voice)
    video_stability = compute_stability(video)
    fused_stability = compute_stability(fused)

    labels = ["Text Only", "Voice Only", "Video Only", "Fused"]
    values = [
        text_stability,
        voice_stability,
        video_stability,
        fused_stability,
    ]

    print("\n=== FUSION STABILITY ===")
    for l, v in zip(labels, values):
        print(f"{l}: {v:.4f}")

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title("Multimodal Fusion Stability Comparison")
    plt.ylabel("Variance (Lower = More Stable)")
    plt.tight_layout()
    plt.savefig(OUTPUT_GRAPH)
    plt.close()

    print(f"\nSaved: {OUTPUT_GRAPH}")


if __name__ == "__main__":
    main()
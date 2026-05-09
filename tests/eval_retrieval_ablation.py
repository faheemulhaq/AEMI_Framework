from __future__ import annotations

import matplotlib.pyplot as plt
from pathlib import Path

ARTIFACT_DIR = Path("artifacts/eval")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_GRAPH = ARTIFACT_DIR / "retrieval_ablation.png"


# -------------------------------------------------
# Simulated test cases (readiness vs clarity)
# -------------------------------------------------
TEST_CASES = [
    # (readiness_score, expected_good_with_retrieval)
    (0.1, False),
    (0.2, False),
    (0.3, False),
    (0.4, True),
    (0.5, True),
    (0.6, True),
    (0.7, True),
    (0.8, True),
    (0.9, True),
]


# -------------------------------------------------
# Strategy 1: Always retrieve
# -------------------------------------------------
def always_retrieve(readiness):
    return True


# -------------------------------------------------
# Strategy 2: Readiness-gated retrieval
# -------------------------------------------------
def gated_retrieve(readiness):
    return readiness >= 0.4


# -------------------------------------------------
# Evaluate clarity score
# -------------------------------------------------
def evaluate_strategy(strategy):
    correct = 0
    for readiness, should_retrieve in TEST_CASES:
        decision = strategy(readiness)
        if decision == should_retrieve:
            correct += 1
    return correct / len(TEST_CASES)


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    always_score = evaluate_strategy(always_retrieve)
    gated_score = evaluate_strategy(gated_retrieve)

    print("\n=== RETRIEVAL ABLATION ===")
    print(f"Always Retrieve Score: {always_score:.2f}")
    print(f"Gated Retrieval Score: {gated_score:.2f}")

    labels = ["Always Retrieve", "Readiness-Gated"]
    values = [always_score * 100, gated_score * 100]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title("Retrieval Strategy Comparison")
    plt.ylabel("Clarity / Helpfulness (%)")
    plt.tight_layout()
    plt.savefig(OUTPUT_GRAPH)
    plt.close()

    print(f"\nSaved: {OUTPUT_GRAPH}")


if __name__ == "__main__":
    main()
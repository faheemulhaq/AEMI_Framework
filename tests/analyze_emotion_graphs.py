from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ARTIFACT_DIR = Path("artifacts/eval")
CSV_PATH = ARTIFACT_DIR / "benchmark_results.csv"

EMOTION_DIR = ARTIFACT_DIR / "emotion_graphs"
EMOTION_DIR.mkdir(parents=True, exist_ok=True)

EMOTION_SUMMARY_CSV = ARTIFACT_DIR / "emotion_wise_summary.csv"
EMOTION_REPORT = ARTIFACT_DIR / "emotion_wise_analysis.md"


def save_single_emotion_graph(emotion: str, row: pd.Series) -> Path:
    metrics = {
        "Intent Accuracy": row["intent_correct"],
        "Action Accuracy": row["action_correct"],
        "Expected Alignment": row["expected_emotional_alignment"],
        "Predicted Alignment": row["predicted_emotional_alignment"],
    }

    path = EMOTION_DIR / f"{emotion.replace(' ', '_').lower()}_analysis.png"

    plt.figure(figsize=(9, 5))
    plt.bar(metrics.keys(), metrics.values())
    plt.title(f"AEMI Performance Analysis for Emotion: {emotion}")
    plt.ylabel("Score (%)")
    plt.ylim(0, 100)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return path


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    required_cols = {
        "system_variant",
        "expected_emotion",
        "intent_correct",
        "action_correct",
        "expected_emotional_alignment",
        "predicted_emotional_alignment",
        "latency_ms",
    }

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in benchmark CSV: {missing}")

    # Focus on AEMI only
    aemi_df = df[df["system_variant"] == "aemi_full"].copy()

    summary = aemi_df.groupby("expected_emotion").agg({
        "case_id": "count",
        "intent_correct": "mean",
        "action_correct": "mean",
        "expected_emotional_alignment": "mean",
        "predicted_emotional_alignment": "mean",
        "latency_ms": "mean",
    }).reset_index()

    summary = summary.rename(columns={"case_id": "case_count"})

    for col in [
        "intent_correct",
        "action_correct",
        "expected_emotional_alignment",
        "predicted_emotional_alignment",
    ]:
        summary[col] *= 100.0

    summary.to_csv(EMOTION_SUMMARY_CSV, index=False)

    print("\n=== AEMI EMOTION-WISE SUMMARY ===")
    print(summary.to_string(index=False))

    report_lines = []
    report_lines.append("# Emotion-wise Graph Analysis")
    report_lines.append("")
    report_lines.append(
        "This section evaluates AEMI performance separately for each expected emotional state. "
        "Each graph shows intent accuracy, action accuracy, expected emotional alignment, and predicted emotional alignment."
    )
    report_lines.append("")

    for _, row in summary.iterrows():
        emotion = str(row["expected_emotion"])
        graph_path = save_single_emotion_graph(emotion, row)

        report_lines.append(f"## Emotion: {emotion}")
        report_lines.append("")
        report_lines.append(f"- Cases: {int(row['case_count'])}")
        report_lines.append(f"- Intent accuracy: {row['intent_correct']:.2f}%")
        report_lines.append(f"- Action accuracy: {row['action_correct']:.2f}%")
        report_lines.append(f"- Expected emotional alignment: {row['expected_emotional_alignment']:.2f}%")
        report_lines.append(f"- Predicted emotional alignment: {row['predicted_emotional_alignment']:.2f}%")
        report_lines.append(f"- Average latency: {row['latency_ms']:.2f} ms")
        report_lines.append(f"- Graph: `{graph_path}`")
        report_lines.append("")

        if row["expected_emotional_alignment"] >= 80:
            interpretation = (
                f"For {emotion}, AEMI shows strong emotional alignment. This means the selected action usually matches "
                "the emotional need represented in the benchmark label."
            )
        elif row["expected_emotional_alignment"] >= 60:
            interpretation = (
                f"For {emotion}, AEMI shows moderate emotional alignment. The framework is generally selecting reasonable "
                "actions, but some cases still need better intent or policy calibration."
            )
        else:
            interpretation = (
                f"For {emotion}, AEMI shows weaker emotional alignment. This emotion should be prioritised for further "
                "policy tuning and benchmark refinement."
            )

        report_lines.append(interpretation)
        report_lines.append("")

    EMOTION_REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nSaved:")
    print(f"- {EMOTION_SUMMARY_CSV}")
    print(f"- {EMOTION_REPORT}")
    print(f"- graphs folder: {EMOTION_DIR}")


if __name__ == "__main__":
    main()
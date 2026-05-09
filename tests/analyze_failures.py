from __future__ import annotations

from pathlib import Path
import pandas as pd

ARTIFACT_DIR = Path("artifacts/eval")
CSV_PATH = ARTIFACT_DIR / "benchmark_results.csv"

FAILURE_CSV = ARTIFACT_DIR / "failure_cases.csv"
FAILURE_MD = ARTIFACT_DIR / "failure_analysis.md"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    # Split long-format CSV into baseline and AEMI rows
    baseline = df[df["system_variant"] == "baseline_rules"].copy()
    aemi = df[df["system_variant"] == "aemi_full"].copy()

    # Rename columns so we can compare side by side
    baseline = baseline.add_prefix("baseline_")
    aemi = aemi.add_prefix("aemi_")

    merged = baseline.merge(
        aemi,
        left_on="baseline_case_id",
        right_on="aemi_case_id",
        how="inner",
    )

    # AEMI wrong, baseline correct
    critical_failures = merged[
        (merged["baseline_action_correct"] == 1)
        & (merged["aemi_action_correct"] == 0)
    ].copy()

    # AEMI intent wrong
    intent_failures = merged[
        merged["aemi_intent_correct"] == 0
    ].copy()

    # AEMI action wrong
    action_failures = merged[
        merged["aemi_action_correct"] == 0
    ].copy()

    print("\n=== FAILURE ANALYSIS ===\n")
    print(f"Total benchmark cases: {len(merged)}")
    print(f"AEMI intent failures: {len(intent_failures)}")
    print(f"AEMI action failures: {len(action_failures)}")
    print(f"Critical failures where baseline was correct but AEMI was wrong: {len(critical_failures)}")

    display_cols = [
        "aemi_case_id",
        "aemi_category",
        "aemi_expected_emotion",
        "aemi_input_text",
        "aemi_expected_intent",
        "aemi_predicted_intent",
        "aemi_expected_actions",
        "baseline_predicted_action",
        "aemi_predicted_action",
        "aemi_action_correct",
        "aemi_expected_emotional_alignment",
    ]

    print("\n=== TOP CRITICAL FAILURES ===\n")
    if critical_failures.empty:
        print("No critical failures found.")
    else:
        print(critical_failures[display_cols].head(25).to_string(index=False))

    critical_failures[display_cols].to_csv(FAILURE_CSV, index=False)

    md = []
    md.append("# Failure Analysis")
    md.append("")
    md.append(f"Total benchmark cases: {len(merged)}")
    md.append(f"AEMI intent failures: {len(intent_failures)}")
    md.append(f"AEMI action failures: {len(action_failures)}")
    md.append(f"Critical failures where baseline was correct but AEMI was wrong: {len(critical_failures)}")
    md.append("")
    md.append("## Interpretation")
    md.append("")
    md.append(
        "The failure analysis separates intent-level errors from action-selection errors. "
        "This is important because AEMI uses a multi-stage pipeline: intent detection first, "
        "then PPO-based policy selection. When the predicted intent is wrong, the policy may still "
        "choose an action that is internally consistent with the predicted state, but mismatched with "
        "the benchmark label."
    )
    md.append("")
    md.append("## Main Failure Pattern")
    md.append("")
    md.append(
        "The main remaining failure pattern is not complete system breakdown, but calibration mismatch. "
        "Some cases are routed to general support, small talk, or clarify when the benchmark expects "
        "a more specific action such as plan, relationship guidance, or safety override."
    )
    md.append("")
    md.append("## Output File")
    md.append("")
    md.append(f"- `{FAILURE_CSV}`")

    FAILURE_MD.write_text("\n".join(md), encoding="utf-8")

    print("\nSaved:")
    print(f"- {FAILURE_CSV}")
    print(f"- {FAILURE_MD}")


if __name__ == "__main__":
    main()
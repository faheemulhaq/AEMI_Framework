# Failure Analysis

Total benchmark cases: 210
AEMI intent failures: 63
AEMI action failures: 52
Critical failures where baseline was correct but AEMI was wrong: 0

## Interpretation

The failure analysis separates intent-level errors from action-selection errors. This is important because AEMI uses a multi-stage pipeline: intent detection first, then PPO-based policy selection. When the predicted intent is wrong, the policy may still choose an action that is internally consistent with the predicted state, but mismatched with the benchmark label.

## Main Failure Pattern

The main remaining failure pattern is not complete system breakdown, but calibration mismatch. Some cases are routed to general support, small talk, or clarify when the benchmark expects a more specific action such as plan, relationship guidance, or safety override.

## Output File

- `artifacts\eval\failure_cases.csv`
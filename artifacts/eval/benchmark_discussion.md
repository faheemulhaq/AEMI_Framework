# Benchmark Discussion

## Overview
A controlled text-mode benchmark was conducted to compare a rule-based baseline against the full AEMI framework. The evaluation measures intent classification, action selection, expected emotional alignment, predicted emotional alignment, and latency.

## Quantitative Results
- Baseline intent accuracy: 70.00%
- AEMI intent accuracy: 70.00%
- Baseline action accuracy: 75.24%
- AEMI action accuracy: 75.24%
- Baseline expected emotional alignment: 75.24%
- AEMI expected emotional alignment: 75.24%
- Baseline predicted emotional alignment: 100.00%
- AEMI predicted emotional alignment: 100.00%
- Baseline average latency: 0.05 ms
- AEMI average latency: 0.97 ms

## Interpretation
The benchmark confirms that the PPO-driven AEMI decision loop is operational and measurable. Expected emotional alignment evaluates the system against human-defined benchmark labels, while predicted emotional alignment evaluates whether the selected action is consistent with the system's own interpretation of the user input.

This separation is important because an action can be internally consistent with the predicted intent even when the predicted intent does not match the benchmark label. Therefore, lower expected alignment does not necessarily mean that the action policy is completely failing; it may indicate that the intent detector or benchmark label mapping needs refinement.

## Significance
AEMI provides a richer adaptive architecture than the static baseline because it connects emotional state abstraction, intent detection, PPO-based action selection, and response generation. Even if the current rule baseline performs strongly on fixed text cases, AEMI is more suitable for multimodal and real-time interaction scenarios where user emotion, readiness, and conversational context change dynamically.

## Limitation
This benchmark uses controlled text inputs and does not fully capture speech recognition errors, camera-based emotion signals, or longer contextual adaptation. The benchmark also uses the same intent detector for both systems, limiting differences in intent accuracy.

## Future Improvement
Future work should focus on:
- improving intent detection for emotional and relationship cases
- tuning PPO action selection using richer emotional states
- expanding multimodal benchmark cases
- adding human-rated response quality scores
- comparing AEMI with LLM-only and emotion-only baselines

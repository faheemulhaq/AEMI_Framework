# Benchmark Summary

This benchmark compares a rule baseline against the PPO-driven AEMI decision loop using fixed text cases.

## Aggregate Results

| System | Cases | Intent Accuracy | Action Accuracy | Expected Emotional Alignment | Predicted Emotional Alignment | Avg Latency (ms) | Avg Response Quality |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_rules | 210 | 70.00% | 75.24% | 75.24% | 100.00% | 0.1 | - |
| aemi_full | 210 | 70.00% | 75.24% | 75.24% | 100.00% | 1.0 | - |
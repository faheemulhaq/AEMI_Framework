from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionState:
    intent: str
    readiness_bucket: str
    valence_bucket: str
    arousal_bucket: str
    trend_bucket: str
    active_mode: str

    def as_key(self) -> str:
        return "|".join([
            self.intent,
            self.readiness_bucket,
            self.valence_bucket,
            self.arousal_bucket,
            self.trend_bucket,
            self.active_mode,
        ])


def bucket_readiness(x: float) -> str:
    if x < 0.35:
        return "low"
    if x < 0.65:
        return "medium"
    return "high"


def bucket_valence(x: float) -> str:
    if x < -0.2:
        return "negative"
    if x > 0.2:
        return "positive"
    return "neutral"


def bucket_arousal(x: float) -> str:
    if x < 0.3:
        return "low"
    if x < 0.7:
        return "medium"
    return "high"


def bucket_trend(x: float) -> str:
    if x < -0.08:
        return "falling"
    if x > 0.08:
        return "rising"
    return "stable"


def build_decision_state(
    *,
    intent: str,
    readiness: float,
    valence: float,
    arousal: float,
    trend: float,
    active_mode: str | None,
) -> DecisionState:
    return DecisionState(
        intent=intent,
        readiness_bucket=bucket_readiness(readiness),
        valence_bucket=bucket_valence(valence),
        arousal_bucket=bucket_arousal(arousal),
        trend_bucket=bucket_trend(trend),
        active_mode=active_mode or "none",
    )
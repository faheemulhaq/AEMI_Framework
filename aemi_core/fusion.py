"""Fusion logic for combining multiple signals (UPGRADED)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import math


EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

SOURCE_PRIORS = {
    "text": 1.00,
    "voice": 0.90,
    "video": 0.75,   # slightly increased (was 0.70)
}

MIN_MODALITY_QUALITY = 0.06     # ↓ allow more participation
MIN_MODALITY_CONFIDENCE = 0.04  # ↓ allow weak signals
MIN_RELIABILITY_TO_PARTICIPATE = 0.08


@dataclass(frozen=True)
class FusionResult:
    fused_emotions: Dict[str, float]
    modality_weights: Dict[str, float]
    modality_reliabilities: Dict[str, float]
    support_mass: float


def _uniform_distribution() -> Dict[str, float]:
    return {e: 1.0 / len(EMOTIONS) for e in EMOTIONS}


def _normalize(dist: Dict[str, float]) -> Dict[str, float]:
    cleaned = {e: max(0.0, float(dist.get(e, 0.0))) for e in EMOTIONS}
    s = sum(cleaned.values())
    if s <= 0:
        return _uniform_distribution()
    return {k: v / s for k, v in cleaned.items()}


def _top_emotion(dist: Dict[str, float]) -> tuple[str, float]:
    norm = _normalize(dist)
    label = max(norm, key=norm.get)
    return label, norm[label]


def _l1_distance(a: Dict[str, float], b: Dict[str, float]) -> float:
    a_norm = _normalize(a)
    b_norm = _normalize(b)
    return float(sum(abs(a_norm[e] - b_norm[e]) for e in EMOTIONS))


# --------------------------------------------------------
# IMPROVED RELIABILITY
# --------------------------------------------------------
def _base_reliability(p) -> float:
    confidence = float(max(0.0, min(1.0, getattr(p, "confidence", 0.0))))
    quality = float(max(0.0, min(1.0, getattr(p, "quality", 0.0))))
    source = str(getattr(p, "source", "unknown"))
    source_prior = SOURCE_PRIORS.get(source, 0.75)

    # Slightly more weight to confidence now
    reliability = (0.7 * confidence + 0.3 * quality) * source_prior

    return float(max(0.0, min(1.0, reliability)))


def _gate_modality(p) -> bool:
    quality = float(max(0.0, min(1.0, getattr(p, "quality", 0.0))))
    confidence = float(max(0.0, min(1.0, getattr(p, "confidence", 0.0))))
    reliability = _base_reliability(p)

    if quality < MIN_MODALITY_QUALITY:
        return False
    if confidence < MIN_MODALITY_CONFIDENCE:
        return False
    if reliability < MIN_RELIABILITY_TO_PARTICIPATE:
        return False
    return True


# --------------------------------------------------------
# AGREEMENT BOOST (NEW — VERY IMPORTANT)
# --------------------------------------------------------
def _agreement_boost(i, normalized_outputs, sources):
    this = normalized_outputs[i]
    this_top, this_prob = _top_emotion(this)

    agreement = 0.0
    count = 0

    for j, other in enumerate(normalized_outputs):
        if j == i:
            continue
        other_top, other_prob = _top_emotion(other)

        if this_top == other_top:
            agreement += 1.0 * min(this_prob, other_prob)
        else:
            agreement += 0.2

        count += 1

    if count == 0:
        return 1.0

    score = agreement / count

    return float(max(0.7, min(1.3, score)))


# --------------------------------------------------------
# AGREEMENT PENALTY (LESS HARSH NOW)
# --------------------------------------------------------
def _agreement_penalty(i, normalized_outputs, sources):
    this_dist = normalized_outputs[i]
    this_source = sources[i]

    distances = []
    for j, other in enumerate(normalized_outputs):
        if j == i:
            continue
        distances.append(_l1_distance(this_dist, other))

    if not distances:
        return 1.0

    mean_distance = sum(distances) / len(distances)
    disagreement = max(0.0, min(1.0, mean_distance / 1.2))

    # less harsh penalties now
    if this_source == "video":
        penalty = 1.0 - 0.35 * disagreement
    elif this_source == "voice":
        penalty = 1.0 - 0.25 * disagreement
    else:
        penalty = 1.0 - 0.15 * disagreement

    return float(max(0.6, min(1.0, penalty)))


# --------------------------------------------------------
# SOFTER NEUTRAL BIAS (REDUCED)
# --------------------------------------------------------
def _stabilize_neutral_bias(dist, source, quality, confidence):
    norm = _normalize(dist)

    strength = 0.5 * quality + 0.5 * confidence

    if source == "video":
        threshold = 0.40
    elif source == "voice":
        threshold = 0.30
    else:
        threshold = 0.20

    if strength >= threshold:
        return norm

    # ↓ reduced neutral push
    shrink = max(0.0, min(0.25, threshold - strength))
    adjusted = {e: norm[e] * (1.0 - shrink) for e in EMOTIONS}
    adjusted["neutral"] += shrink

    return _normalize(adjusted)


# --------------------------------------------------------
# MAIN FUSION
# --------------------------------------------------------
def confidence_weighted_fusion(perception_outputs: List) -> FusionResult:

    if not perception_outputs:
        return FusionResult(
            fused_emotions=_uniform_distribution(),
            modality_weights={},
            modality_reliabilities={},
            support_mass=0.0,
        )

    admitted = [p for p in perception_outputs if _gate_modality(p)]

    if not admitted:
        return FusionResult(
            fused_emotions=_uniform_distribution(),
            modality_weights={},
            modality_reliabilities={},
            support_mass=0.0,
        )

    normalized_outputs = []
    sources = []
    base_reliabilities = []

    for p in admitted:
        source = str(getattr(p, "source", "unknown"))
        quality = float(getattr(p, "quality", 0.0))
        confidence = float(getattr(p, "confidence", 0.0))

        probs = _stabilize_neutral_bias(
            getattr(p, "emotion_probs", {}),
            source,
            quality,
            confidence,
        )

        normalized_outputs.append(probs)
        sources.append(source)
        base_reliabilities.append(_base_reliability(p))

    final_scores = []

    for i, base_rel in enumerate(base_reliabilities):
        penalty = _agreement_penalty(i, normalized_outputs, sources)
        boost = _agreement_boost(i, normalized_outputs, sources)

        top_label, top_prob = _top_emotion(normalized_outputs[i])

        # stronger decisiveness now
        decisiveness_bonus = 0.0
        if top_label != "neutral":
            decisiveness_bonus = 0.12 * max(0.0, top_prob - 0.25)

        score = base_rel * penalty * boost + decisiveness_bonus
        final_scores.append(max(0.0, score))

    score_sum = sum(final_scores)

    if score_sum <= 0:
        weights = [1.0 / len(admitted)] * len(admitted)
    else:
        weights = [s / score_sum for s in final_scores]

    fused = {e: 0.0 for e in EMOTIONS}
    modality_weights = {}
    modality_reliabilities = {}

    for p, probs, weight, score in zip(admitted, normalized_outputs, weights, final_scores):
        source = str(getattr(p, "source", "unknown"))
        modality_weights[source] = round(weight, 4)
        modality_reliabilities[source] = round(score, 4)

        for e in EMOTIONS:
            fused[e] += weight * probs.get(e, 0.0)

    fused = _normalize(fused)

    return FusionResult(
        fused_emotions=fused,
        modality_weights=modality_weights,
        modality_reliabilities=modality_reliabilities,
        support_mass=round(sum(final_scores), 4),
    )
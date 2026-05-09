from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]


@dataclass(frozen=True)
class BeliefState:
    b: Dict[str, float]        # smoothed belief distribution over emotions
    valence: float             # [-1, 1]
    arousal: float             # [0, 1]
    trend: float               # bounded/smoothed delta arousal compared to previous step


def _safe_get(d: Dict[str, float], k: str) -> float:
    return float(d.get(k, 0.0))


def _normalize_probs(d: Dict[str, float]) -> Dict[str, float]:
    cleaned = {e: max(0.0, float(d.get(e, 0.0))) for e in EMOTIONS}
    s = sum(cleaned.values())
    if s <= 0:
        return {e: 1.0 / len(EMOTIONS) for e in EMOTIONS}
    return {k: v / s for k, v in cleaned.items()}


def blend_beliefs(
    current_belief: Dict[str, float],
    previous_belief: Optional[Dict[str, float]] = None,
    alpha: float = 0.65,
) -> Dict[str, float]:
    """
    Exponential belief smoothing.

    alpha:
      - higher => respond faster to current observation
      - lower  => more persistent latent state
    """
    current = _normalize_probs(current_belief)

    if previous_belief is None:
        return current

    prev = _normalize_probs(previous_belief)
    alpha = max(0.0, min(1.0, float(alpha)))

    blended = {
        e: alpha * current[e] + (1.0 - alpha) * prev[e]
        for e in EMOTIONS
    }
    return _normalize_probs(blended)


def compute_valence_arousal(b: Dict[str, float]) -> Tuple[float, float]:
    """
    Emotion distribution -> valence/arousal mapping.

    Valence:
    - joy contributes positive valence
    - anger/fear/sadness/disgust contribute negative valence
    - neutral moderates extremes

    Arousal:
    - anger/fear are high activation
    - surprise is moderately-high activation
    - joy is moderate activation
    - sadness is low-to-moderate activation
    - neutral lowers overall activation
    """
    b = _normalize_probs(b)

    joy = _safe_get(b, "joy")
    neutral = _safe_get(b, "neutral")
    anger = _safe_get(b, "anger")
    fear = _safe_get(b, "fear")
    sadness = _safe_get(b, "sadness")
    disgust = _safe_get(b, "disgust")
    surprise = _safe_get(b, "surprise")

    negative_mass = anger + fear + sadness + disgust

    # Neutral acts as a moderating anchor rather than being positive or negative.
    # This reduces overreaction when the fused state is mostly neutral.
    valence_raw = joy - negative_mass
    valence_moderation = 1.0 - 0.55 * neutral
    valence = valence_raw * valence_moderation
    valence = float(max(-1.0, min(1.0, valence)))

    arousal = (
        1.00 * anger
        + 1.00 * fear
        + 0.78 * surprise
        + 0.42 * joy
        + 0.28 * sadness
        + 0.18 * disgust
        + 0.05 * neutral
    )
    arousal = float(max(0.0, min(1.0, arousal)))

    return valence, arousal


def compute_trend(
    current_arousal: float,
    prev_arousal: Optional[float] = None,
    prev_trend: Optional[float] = None,
    trend_smoothing: float = 0.55,
) -> float:
    """
    Bounded trend estimate over arousal.

    - raw delta captures immediate movement
    - optional smoothing prevents oscillation between turns
    """
    if prev_arousal is None:
        raw_delta = 0.0
    else:
        raw_delta = float(current_arousal - prev_arousal)

    raw_delta = max(-1.0, min(1.0, raw_delta))

    if prev_trend is None:
        return raw_delta

    trend_smoothing = max(0.0, min(1.0, float(trend_smoothing)))
    smoothed = trend_smoothing * raw_delta + (1.0 - trend_smoothing) * float(prev_trend)
    return float(max(-1.0, min(1.0, smoothed)))


def build_belief_state(
    emotion_probs: Dict[str, float],
    prev_belief: Optional[Dict[str, float]] = None,
    prev_arousal: Optional[float] = None,
    prev_trend: Optional[float] = None,
    smoothing_alpha: float = 0.65,
    support_mass: Optional[float] = None,
) -> BeliefState:
    """
    Build a filtered emotional belief state.

    Parameters:
    - emotion_probs: fused observation from multimodal fusion
    - prev_belief: previous latent belief distribution
    - prev_arousal: previous arousal for delta/trend tracking
    - prev_trend: previous trend for smoothing
    - smoothing_alpha: base current-vs-history blending factor
    - support_mass: optional support indicator from fusion. Lower support can
      make the state more conservative.
    """
    observation = _normalize_probs(emotion_probs)

    alpha = float(max(0.15, min(0.95, smoothing_alpha)))

    # If fusion support is weak, trust the current observation less.
    if support_mass is not None:
        # support_mass is expected to be positive and usually modest.
        # squash it into [0,1] conservatively.
        support_factor = max(0.0, min(1.0, float(support_mass) / 1.5))
        alpha = 0.35 + 0.60 * support_factor

    b = blend_beliefs(
        current_belief=observation,
        previous_belief=prev_belief,
        alpha=alpha,
    )

    valence, arousal = compute_valence_arousal(b)
    trend = compute_trend(
        current_arousal=arousal,
        prev_arousal=prev_arousal,
        prev_trend=prev_trend,
        trend_smoothing=0.55,
    )

    return BeliefState(
        b=b,
        valence=valence,
        arousal=arousal,
        trend=trend,
    )
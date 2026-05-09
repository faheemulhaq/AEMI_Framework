from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .decision_state import build_decision_state


INTENT_VOCAB: List[str] = [
    "safety_risk",
    "greeting",
    "small_talk",
    "farewell",
    "acknowledgement",
    "creative_request",
    "information_support",
    "clarification_needed",
    "physical_support",
    "relationship_support",
    "self_regulation",
    "seeking_guidance",
    "goal_support",
    "seeking_comfort",
    "emotional_expression",
    "general_support",
]

ACTIVE_MODE_VOCAB: List[str] = [
    "none",
    "information",
    "guidance",
    "emotional",
    "planning",
    "social",
    "safety",
]

READINESS_BUCKET_VOCAB: List[str] = ["low", "medium", "high"]
VALENCE_BUCKET_VOCAB: List[str] = ["negative", "neutral", "positive"]
AROUSAL_BUCKET_VOCAB: List[str] = ["low", "medium", "high"]
TREND_BUCKET_VOCAB: List[str] = ["falling", "stable", "rising"]

ACTION_VOCAB: List[str] = [
    "social_reply",
    "validate",
    "stabilize",
    "clarify",
    "ground",
    "plan",
    "retrieve",
    "encourage",
    "comfort_support",
    "comfort_then_clarify",
    "validate_and_explore",
    "structured_guidance",
    "goal_clarification",
    "relationship_guidance",
    "safety_override",
]


def _safe_float(x: Optional[float], default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _clip11(x: float) -> float:
    return float(max(-1.0, min(1.0, x)))


def _normalize_prob_dict(
    probs: Optional[Dict[str, float]],
    labels: Sequence[str],
) -> Dict[str, float]:
    if not probs:
        out = {label: 0.0 for label in labels}
        if "neutral" in out:
            out["neutral"] = 1.0
        return out

    cleaned = {label: max(0.0, float(probs.get(label, 0.0))) for label in labels}
    total = sum(cleaned.values())

    if total <= 1e-8:
        out = {label: 0.0 for label in labels}
        if "neutral" in out:
            out["neutral"] = 1.0
        return out

    return {label: float(value / total) for label, value in cleaned.items()}


def _one_hot(value: str, vocab: Sequence[str]) -> List[float]:
    return [1.0 if value == item else 0.0 for item in vocab]


@dataclass(frozen=True)
class EncodedState:
    vector: np.ndarray
    feature_names: List[str]
    metadata: Dict[str, str]

    @property
    def dim(self) -> int:
        return int(self.vector.shape[0])

    def as_batch(self) -> np.ndarray:
        return self.vector.reshape(1, -1).astype(np.float32, copy=False)


def get_action_vocab() -> List[str]:
    return list(ACTION_VOCAB)


def action_to_index(action: str) -> int:
    if action not in ACTION_VOCAB:
        raise ValueError(f"Unknown action '{action}'. Known actions: {ACTION_VOCAB}")
    return ACTION_VOCAB.index(action)


def index_to_action(index: int) -> str:
    if index < 0 or index >= len(ACTION_VOCAB):
        raise ValueError(f"Invalid action index {index}. Range: 0..{len(ACTION_VOCAB)-1}")
    return ACTION_VOCAB[index]


def get_state_dim(include_last_action: bool = True) -> int:
    base_dim = (
        7   # fused emotions
        + 4 # core continuous values
        + 1 # support mass
        + 3 # modality reliabilities
        + len(INTENT_VOCAB)
        + len(ACTIVE_MODE_VOCAB)
        + len(READINESS_BUCKET_VOCAB)
        + len(VALENCE_BUCKET_VOCAB)
        + len(AROUSAL_BUCKET_VOCAB)
        + len(TREND_BUCKET_VOCAB)
    )
    if include_last_action:
        base_dim += len(ACTION_VOCAB)
    return base_dim


def encode_state(
    *,
    emotion_probs: Optional[Dict[str, float]],
    valence: float,
    arousal: float,
    trend: float,
    readiness: float,
    intent: str,
    active_mode: Optional[str] = None,
    support_mass: Optional[float] = None,
    modality_reliabilities: Optional[Dict[str, float]] = None,
    last_action: Optional[str] = None,
    include_last_action: bool = True,
) -> EncodedState:
    """
    Encode AEMI live state into a fixed PPO-ready vector.

    Output layout:
    1. fused emotions (7)
    2. continuous affect/control features
    3. fusion confidence features
    4. intent one-hot
    5. active mode one-hot
    6. bucket one-hots
    7. last action one-hot (optional)

    This preserves your current symbolic structure while adding a true
    numeric state representation for PPO.
    """
    probs = _normalize_prob_dict(
        emotion_probs,
        labels=["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
    )

    valence = _clip11(_safe_float(valence))
    arousal = _clip01(_safe_float(arousal))
    trend = _clip11(_safe_float(trend))
    readiness = _clip01(_safe_float(readiness))
    support_mass = _clip01(_safe_float(support_mass, default=0.0))

    modality_reliabilities = modality_reliabilities or {}
    text_rel = _clip01(_safe_float(modality_reliabilities.get("text"), 0.0))
    voice_rel = _clip01(_safe_float(modality_reliabilities.get("voice"), 0.0))
    video_rel = _clip01(_safe_float(modality_reliabilities.get("video"), 0.0))

    intent = intent if intent in INTENT_VOCAB else "general_support"
    active_mode = active_mode if active_mode in ACTIVE_MODE_VOCAB else "none"

    symbolic = build_decision_state(
        intent=intent,
        readiness=readiness,
        valence=valence,
        arousal=arousal,
        trend=trend,
        active_mode=active_mode,
    )

    features: List[float] = []
    names: List[str] = []

    # ---------------------------------------------------------
    # 1) Emotion distribution
    # ---------------------------------------------------------
    ordered_emotions = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    for label in ordered_emotions:
        features.append(probs[label])
        names.append(f"emotion_{label}")

    # ---------------------------------------------------------
    # 2) Continuous affect / control
    # ---------------------------------------------------------
    continuous_block = {
        "valence": valence,
        "arousal": arousal,
        "trend": trend,
        "readiness": readiness,
        "support_mass": support_mass,
        "reliability_text": text_rel,
        "reliability_voice": voice_rel,
        "reliability_video": video_rel,
    }
    for name, value in continuous_block.items():
        features.append(value)
        names.append(name)

    # ---------------------------------------------------------
    # 3) Intent one-hot
    # ---------------------------------------------------------
    intent_hot = _one_hot(intent, INTENT_VOCAB)
    features.extend(intent_hot)
    names.extend([f"intent_{x}" for x in INTENT_VOCAB])

    # ---------------------------------------------------------
    # 4) Active mode one-hot
    # ---------------------------------------------------------
    mode_hot = _one_hot(active_mode, ACTIVE_MODE_VOCAB)
    features.extend(mode_hot)
    names.extend([f"active_mode_{x}" for x in ACTIVE_MODE_VOCAB])

    # ---------------------------------------------------------
    # 5) Bucket one-hots
    # ---------------------------------------------------------
    readiness_hot = _one_hot(symbolic.readiness_bucket, READINESS_BUCKET_VOCAB)
    valence_hot = _one_hot(symbolic.valence_bucket, VALENCE_BUCKET_VOCAB)
    arousal_hot = _one_hot(symbolic.arousal_bucket, AROUSAL_BUCKET_VOCAB)
    trend_hot = _one_hot(symbolic.trend_bucket, TREND_BUCKET_VOCAB)

    features.extend(readiness_hot)
    names.extend([f"readiness_bucket_{x}" for x in READINESS_BUCKET_VOCAB])

    features.extend(valence_hot)
    names.extend([f"valence_bucket_{x}" for x in VALENCE_BUCKET_VOCAB])

    features.extend(arousal_hot)
    names.extend([f"arousal_bucket_{x}" for x in AROUSAL_BUCKET_VOCAB])

    features.extend(trend_hot)
    names.extend([f"trend_bucket_{x}" for x in TREND_BUCKET_VOCAB])

    # ---------------------------------------------------------
    # 6) Last action one-hot
    # ---------------------------------------------------------
    if include_last_action:
        safe_last_action = last_action if last_action in ACTION_VOCAB else ""
        last_action_hot = _one_hot(safe_last_action, ACTION_VOCAB)
        features.extend(last_action_hot)
        names.extend([f"last_action_{x}" for x in ACTION_VOCAB])

    vector = np.asarray(features, dtype=np.float32)

    metadata = {
        "intent": intent,
        "active_mode": active_mode,
        "readiness_bucket": symbolic.readiness_bucket,
        "valence_bucket": symbolic.valence_bucket,
        "arousal_bucket": symbolic.arousal_bucket,
        "trend_bucket": symbolic.trend_bucket,
    }

    return EncodedState(
        vector=vector,
        feature_names=names,
        metadata=metadata,
    )
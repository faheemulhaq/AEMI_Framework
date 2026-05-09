from dataclasses import dataclass

@dataclass
class ReadinessResult:
    readiness: float
    rationale: str


def compute_readiness(arousal: float, intent: str, trend: float) -> ReadinessResult:
    """
    Readiness in [0,1]. High means user is cognitively ready for advice/info.
    """
    base = 0.45

    if intent in ("advice", "info"):
        base += 0.18
    if intent == "self_regulation":
        base += 0.10

    # Arousal reduces readiness
    score = base - 0.45 * arousal

    # Trend matters: if user is escalating, reduce readiness
    score -= 0.15 * max(0.0, trend)
    score += 0.10 * max(0.0, -trend)

    score = max(0.0, min(1.0, score))

    rationale = f"base={base:.2f}, arousal_penalty={0.45*arousal:.2f}, trend={trend:.2f}"
    return ReadinessResult(readiness=score, rationale=rationale)

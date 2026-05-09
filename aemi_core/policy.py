from dataclasses import dataclass


@dataclass
class PolicyDecision:
    action: str
    rationale: str


ACTIONS = [
    "validate",
    "reflect",
    "clarify",
    "ground",
    "plan",
    "retrieve",
    "encourage",
    "safety_override"
]


def decide_action(intent: str, readiness: float, arousal: float, trend: float) -> PolicyDecision:
    """
    Rule-based policy aligned to the redesigned human-centered intent space.
    """

    # Safety always overrides
    if intent == "safety_risk":
        return PolicyDecision(
            "safety_override",
            "Detected safety risk; override normal policy."
        )

    # Very high overload -> stabilize first (except direct informational requests)
    if arousal >= 0.80 and intent not in ("information_support",):
        return PolicyDecision(
            "validate",
            "High arousal detected; prioritize stabilization first."
        )

    # Emotional expression
    if intent == "emotional_expression":
        if readiness < 0.45:
            return PolicyDecision(
                "validate",
                "User is expressing emotion and needs acknowledgment first."
            )
        return PolicyDecision(
            "clarify",
            "User expressed emotion; gently explore what support is needed."
        )

    # Seeking comfort
    if intent == "seeking_comfort":
        if readiness < 0.55:
            return PolicyDecision(
                "validate",
                "User seeks comfort; lead with emotional reassurance."
            )
        return PolicyDecision(
            "ground",
            "User seeks comfort and is ready for a calming step."
        )

    # Seeking guidance
    if intent == "seeking_guidance":
        if readiness < 0.40:
            return PolicyDecision(
                "validate",
                "User wants guidance but is not ready for full problem-solving yet."
            )
        if readiness < 0.60:
            return PolicyDecision(
                "clarify",
                "User wants guidance; clarify the focus before planning."
            )
        return PolicyDecision(
            "plan",
            "User is ready for practical guidance."
        )

    # Relationship support
    if intent == "relationship_support":
        if readiness < 0.30:
            return PolicyDecision(
                "validate",
                "Relationship issue is emotionally sensitive; stabilize first."
            )
        if readiness < 0.60:
            return PolicyDecision(
                "clarify",
                "Relationship support needs gentle clarification."
            )
        return PolicyDecision(
            "plan",
            "User is ready for thoughtful relationship guidance."
        )

    # Goal support
    if intent == "goal_support":
        if readiness < 0.35:
            return PolicyDecision(
                "encourage",
                "User has a goal but may need encouragement before structure."
            )
        if readiness < 0.60:
            return PolicyDecision(
                "clarify",
                "User has a goal; clarify the next useful direction."
            )
        return PolicyDecision(
            "plan",
            "User is ready for structured goal support."
        )

    # Self regulation
    if intent == "self_regulation":
        if readiness < 0.55:
            return PolicyDecision(
                "validate",
                "User wants to feel better; start with emotional support."
            )
        return PolicyDecision(
            "plan",
            "User is ready for gentle self-regulation options."
        )

    # Information support
    if intent == "information_support":
        # Direct factual queries should usually retrieve, even at moderate readiness
        if readiness >= 0.25:
            return PolicyDecision(
                "retrieve",
                "User asked for factual information; retrieval is appropriate."
            )
        return PolicyDecision(
            "clarify",
            "User asked for information, but the request may still need narrowing."
        )

    # Physical support
    if intent == "physical_support":
        return PolicyDecision(
            "plan",
            "User reports physical discomfort; offer practical recovery guidance."
        )

    # Fallback
    if trend > 0.25:
        return PolicyDecision(
            "ground",
            "Emotional trend is worsening; apply grounding."
        )

    return PolicyDecision(
        "encourage",
        "Default supportive action."
    )
from dataclasses import dataclass
from typing import Optional


@dataclass
class WebSearchDecision:
    should_search: bool
    query: Optional[str]
    reason: str
    boundary_rule: str


def build_web_search_decision(
    user_text: str,
    intent: str,
    readiness: float,
    brain
) -> WebSearchDecision:
    """
    Decide whether external web search should be used.
    This module enforces emotional, safety, and usefulness boundaries.
    """

    text = user_text.lower().strip()

    # 1. Safety boundary
    if intent == "safety_risk":
        return WebSearchDecision(
            should_search=False,
            query=None,
            reason="Safety-risk situations should not use normal web retrieval.",
            boundary_rule="safety_override"
        )

    # 2. Pure factual / explanatory queries should override readiness gate
    if intent == "information_support":
        return WebSearchDecision(
            should_search=True,
            query=user_text,
            reason="Factual query should use Wikipedia grounding.",
            boundary_rule="info_override"
        )

    # 3. Emotional overload boundary for non-factual cases
    if readiness < 0.35 or getattr(brain, "urgency", "low") == "high":
        return WebSearchDecision(
            should_search=False,
            query=None,
            reason="User is not ready for external information; stabilize first.",
            boundary_rule="readiness_gate"
        )

    # 4. Pure emotional support should not trigger search
    if intent in {"seeking_comfort", "emotional_expression"}:
        return WebSearchDecision(
            should_search=False,
            query=None,
            reason="Emotional support should prioritize presence over web retrieval.",
            boundary_rule="emotional_support_boundary"
        )

    # 5. Guidance can search only when external grounding helps
    guidance_markers = [
        "best way",
        "how do i",
        "how can i",
        "resources",
        "techniques",
        "methods",
        "examples",
        "latest",
        "current"
    ]

    if intent == "seeking_guidance":
        if any(m in text for m in guidance_markers):
            return WebSearchDecision(
                should_search=True,
                query=user_text,
                reason="Guidance request would benefit from grounded external information.",
                boundary_rule="guided_grounding"
            )

        return WebSearchDecision(
            should_search=False,
            query=None,
            reason="Guidance can be handled internally first without web search.",
            boundary_rule="internal_guidance_first"
        )

    # 6. Goal support can search when user asks for practical external options
    if intent == "goal_support":
        goal_markers = ["resources", "courses", "books", "websites", "tools", "roadmap"]
        if any(m in text for m in goal_markers):
            return WebSearchDecision(
                should_search=True,
                query=user_text,
                reason="Goal-support request benefits from external resources.",
                boundary_rule="goal_resource_support"
            )

        return WebSearchDecision(
            should_search=False,
            query=None,
            reason="Goal support can begin with internal planning first.",
            boundary_rule="internal_goal_support"
        )

    # 7. Relationship support usually should not search unless explicitly advice/resource based
    if intent == "relationship_support":
        relationship_markers = [
            "how to apologize",
            "how to communicate",
            "healthy relationship advice",
            "trust repair",
            "communication tips"
        ]
        if any(m in text for m in relationship_markers):
            return WebSearchDecision(
                should_search=True,
                query=user_text,
                reason="Relationship guidance may benefit from grounded communication advice.",
                boundary_rule="bounded_relationship_grounding"
            )

        return WebSearchDecision(
            should_search=False,
            query=None,
            reason="Relationship support should begin with contextual emotional reasoning.",
            boundary_rule="internal_relationship_support"
        )

    # 8. Self-regulation may search for evidence-based support if user is ready
    if intent == "self_regulation":
        return WebSearchDecision(
            should_search=True,
            query=f"evidence-based stress relief, calming, and self-regulation methods for: {user_text}",
            reason="User may benefit from grounded self-regulation strategies.",
            boundary_rule="wellbeing_grounding"
        )

    # 9. Physical support can search only for low-risk general guidance
    if intent == "physical_support":
        return WebSearchDecision(
            should_search=True,
            query=f"general low-risk self-care guidance for: {user_text}",
            reason="Physical support may benefit from general grounded self-care guidance.",
            boundary_rule="low_risk_physical_grounding"
        )

    # 10. Default: do not search
    return WebSearchDecision(
        should_search=False,
        query=None,
        reason="No clear need for web grounding in this turn.",
        boundary_rule="default_no_search"
    )
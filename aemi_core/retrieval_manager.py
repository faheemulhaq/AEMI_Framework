from dataclasses import dataclass
from typing import Optional


@dataclass
class RetrievalDecision:
    should_retrieve: bool
    query: Optional[str]
    retrieval_type: str
    rationale: str


def build_retrieval_decision(
    user_text: str,
    intent: str,
    user_need: str,
    readiness: float,
    execution_target: Optional[str] = None
) -> RetrievalDecision:
    t = user_text.lower().strip()

    if readiness < 0.35:
        return RetrievalDecision(
            should_retrieve=False,
            query=None,
            retrieval_type="none",
            rationale="User readiness is low; avoid retrieval overload."
        )

    if intent == "info":
        return RetrievalDecision(
            should_retrieve=True,
            query=user_text,
            retrieval_type="information",
            rationale="User explicitly asked for information."
        )

    if intent == "self_regulation":
        return RetrievalDecision(
            should_retrieve=True,
            query=f"evidence-based ways to relax or improve mood for: {user_text}",
            retrieval_type="wellbeing_support",
            rationale="User may benefit from grounded support suggestions."
        )

    if intent == "relational_advice":
        return RetrievalDecision(
            should_retrieve=True,
            query=f"healthy communication and relationship repair advice for: {user_text}",
            retrieval_type="relationship_support",
            rationale="User needs contextual relationship guidance."
        )

    if execution_target == "study_support":
        return RetrievalDecision(
            should_retrieve=True,
            query=f"study help, key concepts, mistakes, and practice questions for: {user_text}",
            retrieval_type="study_support",
            rationale="Study-oriented support can benefit from retrieval."
        )

    return RetrievalDecision(
        should_retrieve=False,
        query=None,
        retrieval_type="none",
        rationale="No retrieval needed for this turn."
    )
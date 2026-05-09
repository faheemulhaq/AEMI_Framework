from dataclasses import dataclass
from .interaction_planner import InteractionPlan
from .dialogue import DialogueContext


@dataclass
class ResponseContext:
    user_emotional_state: str
    intent: str
    readiness_level: str
    conversational_goal: str
    tone: str
    style: str
    should_ask_question: bool
    should_offer_options: bool
    should_keep_short: bool
    memory_hint: str
    rationale: str


def _infer_emotional_state(valence: float, arousal: float) -> str:
    if valence < -0.6 and arousal > 0.6:
        return "high distress"
    if valence < -0.4 and arousal <= 0.6:
        return "sad or emotionally low"
    if valence > 0.4:
        return "positive or hopeful"
    return "neutral or mixed"


def _infer_readiness_level(readiness: float) -> str:
    if readiness < 0.35:
        return "low"
    if readiness < 0.65:
        return "medium"
    return "high"


def build_response_context(
    intent: str,
    readiness: float,
    valence: float,
    arousal: float,
    trend: float,
    plan: InteractionPlan,
    ctx: DialogueContext
) -> ResponseContext:
    emotional_state = _infer_emotional_state(valence, arousal)
    readiness_level = _infer_readiness_level(readiness)

    should_ask_question = plan.followup_mode in {
        "gentle_check", "simple_choice", "slot_fill",
        "option_select", "severity_check", "open_followup",
        "depth_choice"
    }

    should_offer_options = plan.followup_mode in {
        "simple_choice", "option_select", "depth_choice"
    }

    should_keep_short = arousal > 0.65 or readiness < 0.35

    memory_hint_parts = []
    if "subject" in ctx.slots:
        memory_hint_parts.append(f"subject={ctx.slots['subject']}")
    if "topic" in ctx.slots:
        memory_hint_parts.append(f"topic={ctx.slots['topic']}")
    if "stressor" in ctx.slots:
        memory_hint_parts.append(f"stressor={ctx.slots['stressor']}")

    memory_hint = ", ".join(memory_hint_parts) if memory_hint_parts else "no stored slots yet"

    rationale = (
        f"User state is '{emotional_state}', readiness is '{readiness_level}', "
        f"intent is '{intent}', trend={trend:.3f}. "
        f"Planner goal is '{plan.primary_goal}' using strategy '{plan.strategy}'."
    )

    return ResponseContext(
        user_emotional_state=emotional_state,
        intent=intent,
        readiness_level=readiness_level,
        conversational_goal=plan.primary_goal,
        tone=plan.tone,
        style=plan.response_style,
        should_ask_question=should_ask_question,
        should_offer_options=should_offer_options,
        should_keep_short=should_keep_short,
        memory_hint=memory_hint,
        rationale=rationale
    )
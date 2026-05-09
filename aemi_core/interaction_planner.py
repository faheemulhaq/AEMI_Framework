from dataclasses import dataclass
from .dialogue import DialogueContext


@dataclass
class InteractionPlan:
    primary_goal: str
    strategy: str
    tone: str
    response_style: str
    should_retrieve: bool
    should_execute: bool
    followup_mode: str
    rationale: str


def _has_slot(ctx: DialogueContext, key: str) -> bool:
    return bool((ctx.slots.get(key) or "").strip())


def _pref(ctx: DialogueContext, key: str) -> str:
    return (ctx.slots.get(key) or "").strip().lower()


def build_interaction_plan(
    intent: str,
    readiness: float,
    valence: float,
    arousal: float,
    trend: float,
    ctx: DialogueContext
) -> InteractionPlan:
    """
    Builds a high-level plan for how the framework should respond.

    This is a planning layer, not the final reasoning layer.
    It prepares a strong default strategy which the brain can refine later.
    """

    response_pref = _pref(ctx, "response_style")
    tone_pref = _pref(ctx, "tone_preference")
    stress_pref = _pref(ctx, "stress_preference")
    decision_style = _pref(ctx, "decision_style")
    communication_pref = _pref(ctx, "communication_preference")

    wants_short = response_pref == "short"
    wants_detailed = response_pref == "detailed"
    wants_stepwise = response_pref in {"step-by-step", "step by step"}
    prefers_direct = tone_pref == "direct" or communication_pref == "challenge you directly"
    prefers_comfort = stress_pref == "comfort"
    prefers_practical = stress_pref in {"practical advice", "motivation"} or decision_style in {
        "direct solutions", "solutions"
    }

    # -------------------------------------------------
    # 1) Safety first
    # -------------------------------------------------
    if intent == "safety_risk":
        return InteractionPlan(
            primary_goal="protect_user",
            strategy="safety_override",
            tone="urgent, calm, direct",
            response_style="clear emergency guidance",
            should_retrieve=False,
            should_execute=False,
            followup_mode="safety_check",
            rationale="Safety risk overrides all other planning."
        )

    # -------------------------------------------------
    # 2) Very high overload -> stabilize first
    # -------------------------------------------------
    if arousal >= 0.80:
        return InteractionPlan(
            primary_goal="stabilize_emotion",
            strategy="stabilize",
            tone="calm, warm, grounding",
            response_style="short and low-pressure",
            should_retrieve=False,
            should_execute=False,
            followup_mode="gentle_check",
            rationale="Very high arousal suggests overload; stabilize before anything else."
        )

    # -------------------------------------------------
    # 3) Escalating stress -> reduce pressure early
    # -------------------------------------------------
    if arousal >= 0.72 and trend > 0.18:
        return InteractionPlan(
            primary_goal="reduce_escalation",
            strategy="comfort_then_clarify",
            tone="steady, calming, reassuring",
            response_style="low-pressure and supportive",
            should_retrieve=False,
            should_execute=False,
            followup_mode="simple_choice",
            rationale="High arousal with worsening trend suggests early stress escalation."
        )

    # -------------------------------------------------
    # 4) Negative + low readiness -> comfort before solving
    # -------------------------------------------------
    if readiness < 0.40 and valence < 0:
        return InteractionPlan(
            primary_goal="reduce_pressure",
            strategy="comfort_then_clarify",
            tone="gentle and reassuring",
            response_style="supportive and low-pressure",
            should_retrieve=False,
            should_execute=False,
            followup_mode="simple_choice",
            rationale="Low readiness with negative state suggests comfort before deeper guidance."
        )

    # -------------------------------------------------
    # 5) Mentally tired / low activation state
    # -------------------------------------------------
    if -0.15 <= valence <= 0.15 and arousal < 0.28:
        return InteractionPlan(
            primary_goal="reduce_cognitive_load",
            strategy="ground",
            tone="soft, steady, low-pressure",
            response_style="gentle and simple",
            should_retrieve=False,
            should_execute=False,
            followup_mode="gentle_check",
            rationale="Low arousal with near-neutral valence may indicate mental tiredness."
        )

    # -------------------------------------------------
    # 6) Emotional expression
    # -------------------------------------------------
    if intent == "emotional_expression":
        if valence < -0.45:
            return InteractionPlan(
                primary_goal="emotion_acknowledgement",
                strategy="validate_and_explore",
                tone="warm, gentle, emotionally present",
                response_style="human conversational",
                should_retrieve=False,
                should_execute=False,
                followup_mode="open_followup",
                rationale="Negative emotional expression suggests validation before action."
            )

        if prefers_practical and readiness >= 0.55:
            return InteractionPlan(
                primary_goal="emotion_acknowledgement_then_guidance",
                strategy="validate_and_explore",
                tone="supportive but practical",
                response_style="clear and natural",
                should_retrieve=False,
                should_execute=False,
                followup_mode="open_followup",
                rationale="User expressed emotion but profile suggests practical help may work after acknowledgement."
            )

        return InteractionPlan(
            primary_goal="emotion_acknowledgement",
            strategy="validate",
            tone="warm, emotionally present",
            response_style="natural and supportive",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="Emotional expression suggests acknowledgement and gentle exploration."
        )

    # -------------------------------------------------
    # 7) Seeking comfort
    # -------------------------------------------------
    if intent == "seeking_comfort":
        if prefers_practical and readiness >= 0.50:
            return InteractionPlan(
                primary_goal="comfort_then_next_step",
                strategy="comfort_then_clarify",
                tone="gentle but steady",
                response_style="supportive with light structure",
                should_retrieve=False,
                should_execute=False,
                followup_mode="simple_choice",
                rationale="User seeks comfort, but profile suggests practical support may help after reassurance."
            )

        return InteractionPlan(
            primary_goal="reduce_pressure",
            strategy="comfort_support",
            tone="gentle and reassuring",
            response_style="soft, supportive, low-pressure",
            should_retrieve=False,
            should_execute=False,
            followup_mode="simple_choice",
            rationale="User is explicitly seeking comfort and reassurance."
        )

    # -------------------------------------------------
    # 8) Seeking guidance
    # -------------------------------------------------
    if intent == "seeking_guidance":
        subject = _has_slot(ctx, "subject")
        topic = _has_slot(ctx, "topic")

        style = "step-by-step" if (wants_stepwise or wants_detailed) else "clear and practical"
        tone = "clear, encouraging, practical" if not prefers_direct else "direct, clear, practical"

        if not subject or not topic:
            return InteractionPlan(
                primary_goal="clarify_problem_scope",
                strategy="structured_guidance",
                tone=tone,
                response_style=style,
                should_retrieve=False,
                should_execute=True,
                followup_mode="slot_fill",
                rationale="Guidance request needs subject/topic clarification before execution."
            )

        return InteractionPlan(
            primary_goal="give_clear_next_step",
            strategy="structured_guidance",
            tone=tone,
            response_style=style,
            should_retrieve=False,
            should_execute=True,
            followup_mode="slot_fill",
            rationale="User is seeking guidance and practical direction."
        )

    # -------------------------------------------------
    # 9) Relationship support
    # -------------------------------------------------
    if intent == "relationship_support":
        return InteractionPlan(
            primary_goal="support_relationship_repair",
            strategy="relationship_guidance",
            tone="warm, thoughtful, sincere",
            response_style="natural and human",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="User needs support in a relationship or social situation."
        )

    # -------------------------------------------------
    # 10) Goal support
    # -------------------------------------------------
    if intent == "goal_support":
        return InteractionPlan(
            primary_goal="support_user_goal",
            strategy="goal_clarification",
            tone="supportive and practical" if not prefers_direct else "clear and direct",
            response_style="natural guidance" if not wants_stepwise else "step-by-step",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="User expresses a goal and needs help clarifying the next step."
        )

    # -------------------------------------------------
    # 11) Self regulation
    # -------------------------------------------------
    if intent == "self_regulation":
        return InteractionPlan(
            primary_goal="improve_emotional_state",
            strategy="ground",
            tone="warm and encouraging",
            response_style="simple actionable suggestions" if not wants_short else "brief calming support",
            should_retrieve=True,
            should_execute=False,
            followup_mode="option_select",
            rationale="User wants help regulating mood or mental state."
        )

    # -------------------------------------------------
    # 12) Information support
    # -------------------------------------------------
    if intent == "information_support":
        info_style = "concise explanation"
        if wants_detailed:
            info_style = "clear and well-explained"
        elif wants_stepwise:
            info_style = "structured explanation"

        return InteractionPlan(
            primary_goal="provide_grounded_information",
            strategy="retrieve",
            tone="clear and informative",
            response_style=info_style,
            should_retrieve=True,
            should_execute=False,
            followup_mode="depth_choice",
            rationale="User asked for information or explanation."
        )

    # -------------------------------------------------
    # 13) Physical support
    # -------------------------------------------------
    if intent == "physical_support":
        return InteractionPlan(
            primary_goal="support_recovery",
            strategy="plan",
            tone="calm and practical",
            response_style="short recovery guidance" if wants_short else "simple recovery guidance",
            should_retrieve=False,
            should_execute=False,
            followup_mode="severity_check",
            rationale="User reports physical discomfort or fatigue."
        )

    # -------------------------------------------------
    # 14) Clarification-needed path
    # -------------------------------------------------
    if intent == "clarification_needed":
        return InteractionPlan(
            primary_goal="resolve_reference",
            strategy="clarify",
            tone="clear and careful",
            response_style="short clarification",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="User message is ambiguous and needs clarification."
        )

    # -------------------------------------------------
    # 15) Small talk / greeting / low-stakes social
    # -------------------------------------------------
    if intent in {"greeting", "small_talk", "acknowledgement", "farewell"}:
        return InteractionPlan(
            primary_goal="maintain_social_flow",
            strategy="social_reply",
            tone="natural and friendly",
            response_style="brief conversational",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="Low-stakes social turn."
        )

    # -------------------------------------------------
    # 16) Creative request
    # -------------------------------------------------
    if intent == "creative_request":
        return InteractionPlan(
            primary_goal="engage_creatively",
            strategy="social_reply",
            tone="playful, warm, engaging",
            response_style="creative but concise",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="User is asking for a creative interaction."
        )

    # -------------------------------------------------
    # 17) General support with profile-aware default
    # -------------------------------------------------
    if prefers_comfort:
        return InteractionPlan(
            primary_goal="maintain_supportive_interaction",
            strategy="validate",
            tone="gentle and supportive",
            response_style="human conversational",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="Defaulting to soft support because user profile prefers comfort."
        )

    if prefers_practical:
        return InteractionPlan(
            primary_goal="maintain_supportive_interaction",
            strategy="encourage",
            tone="clear, supportive, practical",
            response_style="natural but useful",
            should_retrieve=False,
            should_execute=False,
            followup_mode="open_followup",
            rationale="Defaulting to practical support because user profile prefers action-oriented help."
        )

    # -------------------------------------------------
    # 18) Default
    # -------------------------------------------------
    return InteractionPlan(
        primary_goal="maintain_supportive_interaction",
        strategy="encourage",
        tone="natural and empathetic",
        response_style="human conversational",
        should_retrieve=False,
        should_execute=False,
        followup_mode="open_followup",
        rationale="Default interaction path."
    )
from dataclasses import dataclass
from typing import Optional, Dict, Any

from .dialogue import DialogueContext
from .interaction_planner import InteractionPlan


@dataclass
class BrainDecision:
    user_need: str
    interaction_goal: str
    recommended_action: str
    tone: str
    style: str
    urgency: str
    should_retrieve: bool
    should_execute: bool
    should_ask_followup: bool
    should_offer_options: bool
    confidence: float
    reasoning: str
    memory_focus: str
    execution_target: Optional[str] = None
    retrieval_query: Optional[str] = None


def _emotional_condition(valence: float, arousal: float, trend: float) -> str:
    """
    Higher-level emotional interpretation from continuous state.
    """
    if arousal >= 0.82 and valence < -0.25:
        return "high_overload"

    if arousal >= 0.75 and trend > 0.20:
        return "escalating_stress"

    if valence < -0.65 and arousal >= 0.40:
        return "distressed_negative"

    if valence < -0.50 and arousal < 0.40:
        return "low_flat"

    if valence < -0.35 and trend > 0.18:
        return "worsening"

    if -0.15 <= valence <= 0.15 and arousal < 0.28:
        return "mentally_tired"

    if valence > 0.45 and arousal < 0.60:
        return "positive_stable"

    if arousal > 0.65 and valence > 0.10:
        return "activated_engaged"

    return "mixed_or_neutral"


def _normalize_pref(value: Optional[str]) -> str:
    return (value or "").strip().lower()


def _has_slot(ctx: DialogueContext, key: str) -> bool:
    return bool((ctx.slots.get(key) or "").strip())


def _infer_user_need(
    intent: str,
    valence: float,
    arousal: float,
    readiness: float,
    ctx: DialogueContext,
    psych: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Infer the actual need behind the message, not just the surface intent.
    """
    emotional_condition = _emotional_condition(valence, arousal, 0.0)
    stress_pref = _normalize_pref(ctx.slots.get("stress_preference"))
    decision_style = _normalize_pref(ctx.slots.get("decision_style"))
    support_mode = _normalize_pref(ctx.slots.get("primary_support_mode"))
    response_style = _normalize_pref(ctx.slots.get("response_style"))
    priority_topics = _normalize_pref(ctx.slots.get("priority_topics"))
    communication_pref = _normalize_pref(ctx.slots.get("communication_preference"))

    dominant_intent = ""
    avg_valence = 0.0
    avg_arousal = 0.0
    if psych:
        dominant_intent = _normalize_pref(psych.get("dominant_intent"))
        avg_valence = float(psych.get("avg_valence", 0.0))
        avg_arousal = float(psych.get("avg_arousal", 0.0))

    # hard intent branches
    if intent == "physical_support":
        return "physical_recovery"

    if intent == "information_support":
        return "information_support"

    if intent == "self_regulation":
        return "emotional_regulation"

    if intent == "relationship_support":
        return "relationship_support"

    if intent == "goal_support":
        return "goal_support"

    if intent in {"greeting", "small_talk", "acknowledgement", "farewell"}:
        return "social_connection"

    if intent == "creative_request":
        return "creative_engagement"

    # study / task support
    if _has_slot(ctx, "subject") and _has_slot(ctx, "topic"):
        return "task_execution"

    # guidance intent
    if intent == "seeking_guidance":
        if readiness < 0.40 or emotional_condition in {"high_overload", "distressed_negative", "escalating_stress"}:
            return "stabilize_then_guide"
        return "practical_guidance"

    # comfort intent
    if intent == "seeking_comfort":
        if decision_style in {"direct solutions", "solutions", "both"} and readiness >= 0.50:
            return "comfort_then_practical"
        return "emotional_support"

    # emotional expression
    if intent == "emotional_expression":
        if emotional_condition in {"high_overload", "distressed_negative"}:
            return "emotional_support"
        if emotional_condition == "mentally_tired":
            return "gentle_recovery_support"
        if readiness >= 0.55 and stress_pref in {"practical advice", "motivation"}:
            return "supportive_guidance"
        return "supportive_understanding"

    # profile-aware defaults
    if support_mode in {"study", "information"}:
        if intent == "general_support" and any(k in priority_topics for k in ["study", "ethics", "ai", "career"]):
            return "clarify_goal_then_support"

    if dominant_intent == "information_support" and response_style in {"detailed", "step-by-step", "step by step"}:
        return "information_support"

    if avg_valence < -0.25 and avg_arousal > 0.55:
        return "emotional_support"

    if avg_valence < -0.15 and stress_pref == "comfort":
        return "emotional_support"

    if emotional_condition == "mentally_tired":
        return "gentle_recovery_support"

    if stress_pref == "practical advice":
        return "practical_guidance"

    if communication_pref == "challenge you directly":
        return "practical_guidance"

    return "supportive_understanding"


def _infer_urgency(
    emotional_condition: str,
    readiness: float,
    intent: str,
    psych: Optional[Dict[str, Any]] = None,
) -> str:
    if intent == "safety_risk":
        return "critical"

    if emotional_condition == "high_overload":
        return "high"

    if emotional_condition == "escalating_stress":
        return "high"

    if emotional_condition in {"distressed_negative", "worsening"}:
        return "medium"

    if intent in {"physical_support", "seeking_guidance"} and readiness >= 0.60:
        return "medium"

    if psych:
        avg_arousal = float(psych.get("avg_arousal", 0.0))
        avg_valence = float(psych.get("avg_valence", 0.0))
        if avg_arousal > 0.65 and avg_valence < -0.20:
            return "medium"

    return "low"


def _retrieval_query(
    intent: str,
    user_text: str,
    ctx: DialogueContext,
    user_need: str,
) -> Optional[str]:
    subject = (ctx.slots.get("subject") or "").strip()
    topic = (ctx.slots.get("topic") or "").strip()
    priority_topics = (ctx.slots.get("priority_topics") or "").strip()

    if intent == "information_support":
        return user_text

    if user_need == "practical_guidance":
        return f"clear practical guidance for: {user_text}"

    if intent == "self_regulation":
        return f"evidence-based mood regulation ideas for: {user_text}"

    if intent == "relationship_support":
        return f"healthy communication and relationship repair guidance for: {user_text}"

    if intent == "seeking_guidance" and subject and topic:
        return f"{subject} {topic} study concepts common mistakes practice questions"

    if user_need == "task_execution" and subject and topic:
        return f"{subject} {topic} step-by-step explanation and practice support"

    if priority_topics and intent == "general_support":
        return f"{priority_topics} helpful background for: {user_text}"

    return None


def _apply_profile_preferences(
    tone: str,
    style: str,
    ctx: DialogueContext,
    user_need: str,
) -> tuple[str, str]:
    tone_pref = _normalize_pref(ctx.slots.get("tone_preference"))
    response_style = _normalize_pref(ctx.slots.get("response_style"))
    communication_pref = _normalize_pref(ctx.slots.get("communication_preference"))
    decision_style = _normalize_pref(ctx.slots.get("decision_style"))
    check_in_pref = _normalize_pref(ctx.slots.get("check_in_preference"))

    # tone preference
    if tone_pref == "direct":
        tone = "clear, direct, respectful"
    elif tone_pref == "gentle":
        tone = "warm, gentle, reassuring"

    # communication preference
    if communication_pref == "balance both":
        tone = "warm but honest"
    elif communication_pref == "guide you gently":
        tone = "gentle, low-pressure, reassuring"
    elif communication_pref == "challenge you directly":
        tone = "direct, constructive, grounded"

    # response style
    if response_style == "short":
        style = "brief and practical"
    elif response_style == "detailed":
        style = "clear and well-explained"
    elif response_style in {"step-by-step", "step by step"}:
        style = "structured and step-by-step"

    # decision style overlay
    if decision_style in {"direct solutions", "solutions"} and user_need in {
        "practical_guidance",
        "supportive_guidance",
        "comfort_then_practical",
    }:
        style = "practical and action-first"

    # check-in preference
    if check_in_pref == "only when needed" and user_need not in {
        "emotional_support",
        "gentle_recovery_support",
    }:
        style = style + ", low-check-in"

    return tone, style


def make_brain_decision(
    user_text: str,
    intent: str,
    readiness: float,
    valence: float,
    arousal: float,
    trend: float,
    plan: InteractionPlan,
    ctx: DialogueContext,
    safety_risk: str = "low",
    memory_summary: Optional[Dict[str, Any]] = None,
    psych: Optional[Dict[str, Any]] = None,
) -> BrainDecision:
    """
    Central reasoning layer for AEMI.
    Converts low-level state into a higher-level, personalized decision.
    """

    if safety_risk == "high" or intent == "safety_risk":
        return BrainDecision(
            user_need="safety_support",
            interaction_goal="protect_user",
            recommended_action="safety_override",
            tone="urgent, calm, direct",
            style="clear emergency guidance",
            urgency="critical",
            should_retrieve=False,
            should_execute=False,
            should_ask_followup=True,
            should_offer_options=False,
            confidence=0.99,
            reasoning="High safety risk overrides all other interaction logic.",
            memory_focus="store crisis event and escalate safely",
            execution_target=None,
            retrieval_query=None,
        )

    emotional_condition = _emotional_condition(valence, arousal, trend)
    user_need = _infer_user_need(intent, valence, arousal, readiness, ctx, psych)
    urgency = _infer_urgency(emotional_condition, readiness, intent, psych)

    recommended_action = plan.strategy
    should_retrieve = plan.should_retrieve
    should_execute = plan.should_execute
    should_ask_followup = True
    should_offer_options = plan.followup_mode in {"simple_choice", "option_select", "depth_choice"}

    execution_target = None

    # execution routing
    if user_need == "task_execution" and _has_slot(ctx, "subject") and _has_slot(ctx, "topic"):
        execution_target = "study_support"

    if intent == "seeking_guidance" and _has_slot(ctx, "subject") and _has_slot(ctx, "topic"):
        should_execute = True
        execution_target = "study_support"

    if intent == "physical_support":
        execution_target = "recovery_support"

    # action overrides
    if intent == "relationship_support":
        recommended_action = "relationship_guidance"
        should_execute = False
        should_retrieve = False

    elif intent == "goal_support":
        recommended_action = "goal_clarification"
        should_execute = False
        should_retrieve = False

    elif intent == "seeking_comfort":
        recommended_action = "comfort_support"
        should_execute = False
        should_retrieve = False

    elif intent == "creative_request":
        recommended_action = "social_reply"
        should_execute = False
        should_retrieve = False

    elif intent in {"greeting", "small_talk", "acknowledgement", "farewell"}:
        recommended_action = "social_reply"
        should_execute = False
        should_retrieve = False

    if user_need == "emotional_support":
        recommended_action = "stabilize"
        should_execute = False
        should_retrieve = False
        should_offer_options = False

    elif user_need == "gentle_recovery_support":
        recommended_action = "ground"
        should_execute = False
        should_retrieve = False
        should_offer_options = False

    elif user_need == "stabilize_then_guide":
        recommended_action = "comfort_then_clarify"
        should_execute = False
        should_retrieve = False
        should_offer_options = False

    elif user_need == "comfort_then_practical":
        recommended_action = "validate_and_explore"
        should_execute = False
        should_retrieve = False

    elif user_need == "supportive_guidance":
        recommended_action = "structured_guidance"
        should_execute = False
        should_retrieve = False

    elif user_need == "information_support" and readiness >= 0.45:
        recommended_action = "retrieve"
        should_retrieve = True

    elif user_need == "task_execution":
        recommended_action = "structured_guidance"
        should_execute = True
        should_retrieve = False

    # overload rule stays strongest after safety
    if emotional_condition in {"high_overload", "escalating_stress"}:
        recommended_action = "stabilize"
        should_execute = False
        should_retrieve = False
        should_offer_options = False

    retrieval_query = _retrieval_query(intent, user_text, ctx, user_need) if should_retrieve else None

    # base tone/style from plan
    tone = plan.tone
    style = plan.response_style

    # condition-aware tone/style
    if emotional_condition == "high_overload":
        tone = "calm, warm, grounding"
        style = "short and low-pressure"

    elif emotional_condition == "mentally_tired":
        tone = "soft, steady, low-pressure"
        style = "gentle and simple"

    elif user_need == "relationship_support":
        tone = "warm, thoughtful, sincere"
        style = "human and emotionally aware"

    elif user_need in {"practical_guidance", "supportive_guidance"}:
        tone = "clear, encouraging, practical"
        style = "structured but natural"

    elif user_need == "information_support":
        tone = "clear, grounded, helpful"
        style = "concise and informative"

    elif user_need == "emotional_support":
        tone = "gentle, reassuring, present"
        style = "soft and supportive"

    elif user_need == "task_execution":
        tone = "clear, focused, supportive"
        style = "step-by-step and practical"

    elif user_need == "creative_engagement":
        tone = "engaging, imaginative, warm"
        style = "creative but clear"

    elif user_need == "social_connection":
        tone = "friendly, light, natural"
        style = "brief and conversational"

    tone, style = _apply_profile_preferences(tone, style, ctx, user_need)

    # memory-based personalization
    if memory_summary:
        preferred_tone = memory_summary.get("preferred_tone")
        preferred_style = memory_summary.get("preferred_style")
        if preferred_tone:
            tone = preferred_tone
        if preferred_style:
            style = preferred_style

    # confidence calculation
    confidence = 0.68

    if intent in {
        "seeking_guidance",
        "information_support",
        "self_regulation",
        "relationship_support",
        "physical_support",
        "seeking_comfort",
        "goal_support",
        "greeting",
        "small_talk",
        "creative_request",
    }:
        confidence += 0.10

    if readiness >= 0.60:
        confidence += 0.05

    if emotional_condition in {"high_overload", "mentally_tired", "distressed_negative"}:
        confidence += 0.05

    if psych and int(psych.get("interaction_count", 0)) >= 5:
        confidence += 0.03

    confidence = min(confidence, 0.95)

    # memory focus
    memory_focus = "track effective action and emotional change"

    if user_need == "relationship_support":
        memory_focus = "track preferred support style in relational situations"
    elif user_need in {"practical_guidance", "supportive_guidance"}:
        memory_focus = "track which guidance structure works best"
    elif user_need in {"emotional_support", "gentle_recovery_support"}:
        memory_focus = "track calming interventions and emotional trend"
    elif user_need == "physical_recovery":
        memory_focus = "track symptoms and recovery guidance effectiveness"
    elif user_need == "goal_support":
        memory_focus = "track how the user responds to encouragement and structure"
    elif user_need == "information_support":
        memory_focus = "track preferred explanation depth and useful topic patterns"
    elif user_need == "task_execution":
        memory_focus = "track learning preferences and difficulty areas"
    elif user_need == "social_connection":
        memory_focus = "track conversational comfort and greeting style"

    reasoning = (
        f"Intent='{intent}', need='{user_need}', emotional_condition='{emotional_condition}', "
        f"readiness={readiness:.3f}, valence={valence:.3f}, arousal={arousal:.3f}, trend={trend:.3f}. "
        f"Action='{recommended_action}', retrieve={should_retrieve}, execute={should_execute}, "
        f"tone='{tone}', style='{style}'."
    )

    return BrainDecision(
        user_need=user_need,
        interaction_goal=plan.primary_goal,
        recommended_action=recommended_action,
        tone=tone,
        style=style,
        urgency=urgency,
        should_retrieve=should_retrieve,
        should_execute=should_execute,
        should_ask_followup=should_ask_followup,
        should_offer_options=should_offer_options,
        confidence=confidence,
        reasoning=reasoning,
        memory_focus=memory_focus,
        execution_target=execution_target,
        retrieval_query=retrieval_query,
    )
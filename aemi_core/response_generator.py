from dataclasses import dataclass
from typing import Optional
from .dialogue import DialogueContext


@dataclass
class Response:
    text: str
    followup_question: Optional[str] = None


def _clean_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def _slot(ctx: DialogueContext, key: str) -> str:
    return (ctx.slots.get(key) or "").strip()


def _name_prefix(ctx: DialogueContext) -> str:
    if ctx.session_user_name:
        return f"{ctx.session_user_name}, "
    return ""


def generate_response(action: str, user_text: str, intent: str, ctx: DialogueContext) -> Response:
    """
    Structured response generator (CONTROL LAYER).

    This does NOT replace the LLM.
    It provides:
    - response framing
    - follow-up control
    - conversational scaffolding
    - low-latency short replies for simple turns
    """

    t = _clean_text(user_text).lower()
    subject = _slot(ctx, "subject")
    topic = _slot(ctx, "topic")
    primary_support_mode = _slot(ctx, "primary_support_mode").lower()
    response_style = _slot(ctx, "response_style").lower()
    stress_preference = _slot(ctx, "stress_preference").lower()
    tone_preference = _slot(ctx, "tone_preference").lower()
    decision_style = _slot(ctx, "decision_style").lower()
    communication_preference = _slot(ctx, "communication_preference").lower()
    name_prefix = _name_prefix(ctx)

    wants_detail = response_style in {"detailed", "step-by-step", "step by step"}
    wants_direct = tone_preference == "direct" or communication_preference in {"challenge you directly", "balance both"}
    prefers_practical = stress_preference in {"practical advice", "motivation"} or decision_style == "direct solutions"

    # -----------------------------------
    # 1) Social reply
    # -----------------------------------
    if action == "social_reply":
        if intent == "greeting":
            if primary_support_mode:
                if ctx.session_user_name:
                    return Response(
                        text=f"Hi {ctx.session_user_name}.",
                        followup_question=f"What would you like help with today?"
                    )
                return Response(
                    text="Hi.",
                    followup_question="What would you like help with today?"
                )

            if ctx.session_user_name:
                return Response(
                    text=f"Hi {ctx.session_user_name}.",
                    followup_question="What would you like to talk about or work on?"
                )
            return Response(
                text="Hi.",
                followup_question="What would you like to talk about or work on?"
            )

        if intent == "small_talk":
            if t in {"how are you", "how are you?"}:
                return Response(
                    text="I’m doing well and I’m here with you.",
                    followup_question="What would you like to talk about?"
                )

            if t in {
                "what are you doing",
                "what are you doing?",
                "what are you doing now",
                "what are you doing now?",
                "what are you up to",
                "what are you up to?",
                "what's up",
                "whats up",
            }:
                return Response(
                    text="I’m here, paying attention to you.",
                    followup_question="What would you like to talk about or work on?"
                )

            return Response(
                text="I’m here with you.",
                followup_question="What would you like to talk about?"
            )

        if intent == "acknowledgement":
            return Response(
                text="Alright.",
                followup_question=None
            )

        if intent == "farewell":
            return Response(
                text="Take care.",
                followup_question=None
            )

        if intent == "creative_request":
            return Response(
                text="Sure.",
                followup_question="Do you want it short, emotional, or imaginative?"
            )

        return Response(
            text="I’m here.",
            followup_question=None
        )

    # -----------------------------------
    # 2) Emotional validation / stabilization
    # -----------------------------------
    if action in {"validate", "stabilize", "comfort_support"}:
        if intent in {"emotional_expression", "seeking_comfort"}:
            if prefers_practical:
                return Response(
                    text=f"{name_prefix}I hear you. This feels heavy right now, and we do not need to solve all of it at once.",
                    followup_question="Would you like comfort first, or one small practical next step?"
                )

            return Response(
                text=f"{name_prefix}I hear you. That sounds heavy right now, and you do not have to sort everything out at once.",
                followup_question="What would help more right now: comfort, or one small next step?"
            )

        if intent == "relationship_support":
            return Response(
                text=f"{name_prefix}I can see this matters to you, and we can handle it carefully.",
                followup_question="What feels most important right now: understanding what happened, or deciding what to do next?"
            )

        if intent == "physical_support":
            return Response(
                text=f"{name_prefix}It sounds like your body needs a little care right now.",
                followup_question="What feels strongest right now: tiredness, headache, dizziness, or something else?"
            )

        return Response(
            text=f"{name_prefix}I hear you. Let’s slow this down a little.",
            followup_question="What feels most important right now?"
        )

    # -----------------------------------
    # 3) Comfort then clarify
    # -----------------------------------
    if action in {"comfort_then_clarify", "validate_and_explore"}:
        if intent in {"seeking_guidance", "goal_support"}:
            if wants_direct:
                return Response(
                    text=f"{name_prefix}You do not need to fix everything right now. Let’s focus on the part that matters most first.",
                    followup_question="What is the main part you want help with first?"
                )

            return Response(
                text=f"{name_prefix}You do not have to solve all of this at once. We can make it simpler together.",
                followup_question="What is the main part you want help with first?"
            )

        if intent in {"emotional_expression", "seeking_comfort"}:
            if stress_preference == "comfort":
                return Response(
                    text=f"{name_prefix}I’m with you. We can stay with this for a moment without rushing.",
                    followup_question="What feels hardest right now?"
                )

            return Response(
                text=f"{name_prefix}I’m with you. Let’s make this feel a little lighter before we figure out the next step.",
                followup_question="What feels hardest right now?"
            )

        return Response(
            text=f"{name_prefix}I’m with you, and we can take this one part at a time.",
            followup_question="Which part feels most important right now?"
        )

    # -----------------------------------
    # 4) Clarification
    # -----------------------------------
    if action == "clarify":
        if intent == "information_support":
            if wants_detail:
                return Response(
                    text="I can explain that clearly.",
                    followup_question="Do you want the short version first, or a deeper explanation?"
                )

            return Response(
                text="I can help with that clearly.",
                followup_question="Do you want the short version or a slightly deeper explanation?"
            )

        if intent == "clarification_needed":
            return Response(
                text="I do not want to guess the wrong thing.",
                followup_question="What exactly are you referring to?"
            )

        if intent in {"seeking_guidance", "goal_support", "relationship_support"}:
            return Response(
                text="I can help, but I want to focus on the right part first.",
                followup_question="What is the main part you want help with?"
            )

        if intent == "emotional_expression":
            return Response(
                text="I’m with you.",
                followup_question="What would help most right now?"
            )

        return Response(
            text="I can help, but I want to make sure I focus on the right thing.",
            followup_question="Can you tell me a little more about what you need?"
        )

    # -----------------------------------
    # 5) Grounding / regulation
    # -----------------------------------
    if action == "ground":
        if intent == "self_regulation":
            if prefers_practical:
                return Response(
                    text="Let’s reset this for a moment. Take one slow breath in, hold briefly, then breathe out a little longer.",
                    followup_question="After that, what feels easiest right now: a short break, movement, or talking it through?"
                )

            return Response(
                text="Let’s reset this for a moment. Take one slow breath in, hold briefly, then breathe out a little longer.",
                followup_question="After that, what feels easiest right now: a short walk, a break, or calming music?"
            )

        return Response(
            text="Let’s slow this down for a moment. Take one slow breath in, hold briefly, then breathe out a little longer.",
            followup_question="After that, what feels like the biggest issue right now?"
        )

    # -----------------------------------
    # 6) Planning / structured guidance
    # -----------------------------------
    if action in {"plan", "structured_guidance", "goal_clarification", "relationship_guidance"}:
        if intent == "seeking_guidance":
            if not subject:
                return Response(
                    text="Let’s make this simpler by starting with just one subject.",
                    followup_question="Which subject are you working on?"
                )

            if not topic:
                return Response(
                    text=f"Okay — {subject}. Let’s narrow it down.",
                    followup_question="Which topic feels hardest right now?"
                )

            if wants_detail or response_style in {"step-by-step", "step by step"}:
                return Response(
                    text=f"Here’s a simple plan for {subject} and {topic}: understand the basics, do a few focused examples, then check the mistakes carefully.",
                    followup_question="Do you want practice questions for this topic?"
                )

            return Response(
                text=f"Let’s handle {subject} and {topic} one step at a time.",
                followup_question="Do you want practice questions for this topic?"
            )

        if intent == "self_regulation":
            return Response(
                text="Let’s reset things with one small step that feels doable right now.",
                followup_question="Which one feels easiest right now: a short walk, a short break, or calming music?"
            )

        if intent == "goal_support":
            if wants_direct:
                return Response(
                    text="Let’s make this manageable by choosing one clear next step.",
                    followup_question="What is the one outcome you want most right now?"
                )

            return Response(
                text="Let’s make this manageable by choosing one clear next step.",
                followup_question="What is the one outcome you want most right now?"
            )

        if intent == "relationship_support":
            return Response(
                text="Let’s handle this carefully and keep it simple.",
                followup_question="What matters most right now: apologizing, explaining, or rebuilding trust?"
            )

        if intent == "physical_support":
            return Response(
                text="Let’s take a practical recovery step first.",
                followup_question="What symptom is bothering you the most right now?"
            )

        return Response(
            text="Let’s take one small step forward.",
            followup_question="What outcome do you want right now?"
        )

    # -----------------------------------
    # 7) Retrieval / information mode
    # -----------------------------------
    if action == "retrieve":
        if intent == "information_support":
            if wants_detail:
                return Response(
                    text="I’ll give you the clearest answer I can.",
                    followup_question=None
                )

            return Response(
                text="I’ll answer that clearly.",
                followup_question=None
            )

        return Response(
            text="Let me answer that clearly.",
            followup_question=None
        )

    # -----------------------------------
    # 8) Encouragement
    # -----------------------------------
    if action == "encourage":
        if intent == "general_support":
            if prefers_practical:
                return Response(
                    text="I’m here and ready to help.",
                    followup_question="What do you want to work through first?"
                )

            return Response(
                text="I’m here and ready to help.",
                followup_question="What would you like to work through?"
            )

        if intent == "goal_support":
            return Response(
                text="You do not need to solve everything at once.",
                followup_question="What is one step you feel able to take?"
            )

        return Response(
            text="We can take this one step at a time.",
            followup_question="What feels most useful right now?"
        )

    # -----------------------------------
    # 9) Safety override placeholder
    # -----------------------------------
    if action == "safety_override":
        return Response(
            text="Your safety matters most right now.",
            followup_question=None
        )

    # -----------------------------------
    # 10) Final fallback
    # -----------------------------------
    return Response(
        text="I’m here with you.",
        followup_question="What feels most important right now?"
    )
from .interaction_planner import InteractionPlan
from .dialogue import DialogueContext


def generate_dynamic_response(
    user_text: str,
    plan: InteractionPlan,
    ctx: DialogueContext
) -> str:
    """
    Generate a more natural response from the interaction plan.
    This is still framework-controlled, but less rigid than fixed templates.
    """

    if plan.primary_goal == "stabilize_emotion":
        return (
            "I can hear that this feels intense right now. "
            "Let’s slow it down a little first — you don’t need to solve everything at once."
        )

    if plan.primary_goal == "reduce_pressure":
        return (
            "It sounds like this is weighing on you. "
            "We don’t have to jump into solutions immediately — let’s make the next step feel lighter."
        )

    if plan.primary_goal == "give_clear_next_step":
        if "subject" not in ctx.slots:
            return (
                "Okay — let’s make this manageable. "
                "We’ll start small instead of trying to fix everything at once. "
                "Tell me the one subject you want to focus on first."
            )

        if "topic" not in ctx.slots:
            subject = ctx.slots["subject"]
            return (
                f"Good choice — {subject} is a clear starting point. "
                f"Now tell me the one topic inside {subject} that feels hardest right now."
            )

        subject = ctx.slots["subject"]
        topic = ctx.slots["topic"]
        return (
            f"Alright — since you picked {subject} and {topic}, "
            f"the best next step is to focus on that one area and build confidence from there."
        )

    if plan.primary_goal == "improve_emotional_state":
        return (
            "You’re already doing something positive by wanting to shift your mood. "
            "Let’s go with something gentle and realistic, not something that feels like pressure."
        )

    if plan.primary_goal == "support_recovery":
        return (
            "That sounds more like your body asking for a reset. "
            "Let’s focus on helping you recover a bit before doing anything demanding."
        )

    if plan.primary_goal == "provide_grounded_information":
        return (
            "I can help with that. "
            "I’ll keep it clear and useful rather than overloading you."
        )

    return (
        "I’m here with you. "
        "Let’s take this one step at a time and figure out what would help most right now."
    )
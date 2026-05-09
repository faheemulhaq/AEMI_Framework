from .response_context_builder import ResponseContext
from .dialogue import DialogueContext


def generate_llm_style_response(
    user_text: str,
    response_context: ResponseContext,
    ctx: DialogueContext
) -> str:
    """
    Framework-ready dynamic response generator.
    This is not a fixed-template switchboard.
    It builds a response from state, tone, goal, and memory hints.
    Later this can be replaced by a real LLM/API call.
    """

    emotional_state = response_context.user_emotional_state
    goal = response_context.conversational_goal
    readiness = response_context.readiness_level
    memory_hint = response_context.memory_hint

    # Opening based on emotional state
    if emotional_state == "high distress":
        opening = (
            "I can feel that this is hitting you pretty hard right now. "
            "Let’s not force everything at once."
        )
    elif emotional_state == "sad or emotionally low":
        opening = (
            "It sounds like this is weighing on you in a real way. "
            "We can take it gently and still make progress."
        )
    elif emotional_state == "positive or hopeful":
        opening = (
            "That gives me something good to work with. "
            "We can build on that energy."
        )
    else:
        opening = (
            "I’m with you. "
            "Let’s work through this in a way that feels manageable."
        )

    # Main body from conversational goal
    if goal == "give_clear_next_step":
        if "subject=" not in memory_hint:
            body = (
                "The best thing we can do now is reduce the size of the problem. "
                "Pick just one subject first, and we’ll build from there."
            )
        elif "topic=" not in memory_hint:
            subject = ctx.slots.get("subject", "that subject")
            body = (
                f"Good — {subject} gives us a clear starting point. "
                f"Now we just need the one topic inside {subject} that feels hardest."
            )
        else:
            subject = ctx.slots.get("subject", "the subject")
            topic = ctx.slots.get("topic", "the topic")
            body = (
                f"Now that we know it’s {subject} and specifically {topic}, "
                f"we can stop thinking broadly and focus on one concrete next move."
            )

    elif goal == "reduce_pressure":
        body = (
            "Right now the priority is not to solve everything perfectly. "
            "It’s to lower the pressure enough so you can think more clearly."
        )

    elif goal == "improve_emotional_state":
        body = (
            "You don’t need a huge solution right now. "
            "Something small, comforting, and realistic will help more than pressure."
        )

    elif goal == "support_recovery":
        body = (
            "This sounds like something your body needs support with, not something you should push through immediately."
        )

    elif goal == "provide_grounded_information":
        body = (
            "I can give you something clear and useful without overloading you."
        )

    elif goal == "support_relationship_repair":
        body = (
            "What matters here is being genuine, not perfect. "
            "If you care about her, the strongest next step is usually honesty, kindness, and consistency rather than trying to force something big."
        )

    elif goal == "support_user_goal":
        body = (
            "That gives us something real to work with. "
            "Instead of trying to do everything at once, we can turn that intention into one meaningful next step."
        )

    else:
        body = (
            "We’ll take the next step based on what feels most useful for you right now."
        )

    # Closing depends on readiness
    if readiness == "low":
        closing = "We can keep this simple and light."
    elif readiness == "medium":
        closing = "I think we can take one useful step from here."
    else:
        closing = "You seem ready for something more concrete, so we can move forward directly."

    response = f"{opening} {body} {closing}"
    return " ".join(response.split())
from typing import Optional
from .dialogue import DialogueContext

def maybe_fill_slot(user_text: str, ctx: DialogueContext) -> Optional[str]:
    """
    If the system asked for a slot value (subject/topic/etc.), store it and return the slot name.
    Otherwise return None.
    """
    t = user_text.strip()
    if not t:
        return None

    if ctx.pending_question == "slot_subject":
        ctx.slots["subject"] = t
        return "subject"

    if ctx.pending_question == "slot_topic":
        ctx.slots["topic"] = t
        return "topic"

    if ctx.pending_question == "slot_stressor":
        ctx.slots["stressor"] = t
        return "stressor"

    return None
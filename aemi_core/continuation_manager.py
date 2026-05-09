from dataclasses import dataclass
from typing import Optional
from .dialogue import DialogueContext


@dataclass
class ContinuationResult:
    matched: bool
    intent: Optional[str] = None
    rationale: Optional[str] = None


def interpret_short_reply(text: str, ctx: DialogueContext) -> ContinuationResult:
    if ctx is None:
        return ContinuationResult(matched=False)

    t = text.lower().strip()

    yes_words = {"yes", "yeah", "yep", "ok", "okay", "sure", "please do"}
    no_words = {"no", "nope", "not now"}
    expand_words = {"tell me more", "more", "go on", "continue", "explain more"}
    simplify_words = {
         "simplify it",
         "can you simplify it",
         "can u simplify it",
         "make it simple",
         "explain simply",
         "simpler",
         "simple version",
         "say it simply",
         "explain in simple words",
    }
    short_answer_words = {"short answer", "brief answer", "just short"}
    detailed_words = {"detailed explanation", "more detail", "explain in detail"}

    active_mode = getattr(ctx, "active_mode", None)
    expected_user_reply = getattr(ctx, "expected_user_reply", None)
    last_response_type = getattr(ctx, "last_response_type", None)

    # ----------------------------------
    # 1) Simplification requests
    # ----------------------------------
    if t in simplify_words:
        return ContinuationResult(
            matched=True,
            intent="continuation_simplify",
            rationale="User asked for a simpler continuation of the current thread."
        )

    # ----------------------------------
    # 2) Expand / continue requests
    # ----------------------------------
    if t in expand_words:
        return ContinuationResult(
            matched=True,
            intent="continuation_expand",
            rationale="User asked to continue or expand the current thread."
        )

    # ----------------------------------
    # 3) Answer-length preferences
    # ----------------------------------
    if t in short_answer_words:
        return ContinuationResult(
            matched=True,
            intent="continuation_short_answer",
            rationale="User requested a shorter continuation of the current answer."
        )

    if t in detailed_words:
        return ContinuationResult(
            matched=True,
            intent="continuation_detailed_answer",
            rationale="User requested a more detailed continuation of the current answer."
        )

    # ----------------------------------
    # 4) Yes / okay / confirmation
    # ----------------------------------
    if t in yes_words:
        if expected_user_reply in {"confirm_or_decline", "option_select"}:
            return ContinuationResult(
                matched=True,
                intent="continuation_confirmation",
                rationale="Short affirmative reply continuing the active thread."
            )

        if active_mode in {"information", "guidance"}:
            return ContinuationResult(
                matched=True,
                intent="continuation_confirmation",
                rationale="Short affirmative reply continuing an information or guidance thread."
            )

        if active_mode == "emotional" and last_response_type in {"comfort_or_guidance", "generic"}:
            return ContinuationResult(
                matched=True,
                intent="continuation_confirmation",
                rationale="Short affirmative reply continuing an emotional-support thread."
            )

    # ----------------------------------
    # 5) No / decline
    # ----------------------------------
    if t in no_words:
        if expected_user_reply in {"tell me more", "more", "go on", "continue", "explain more", "say more"}:
            return ContinuationResult(
                matched=True,
                intent="continuation_decline",
                rationale="Short negative reply continuing the active thread."
            )

    return ContinuationResult(matched=False)
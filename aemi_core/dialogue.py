from dataclasses import dataclass, field
from typing import Optional, Dict


@dataclass
class DialogueContext:
    pending_question: Optional[str] = None
    last_followup: Optional[str] = None
    slots: Dict[str, str] = field(default_factory=dict)

    # conversation state
    active_thread: Optional[str] = None
    active_mode: Optional[str] = None
    active_entity: Optional[str] = None
    last_system_action: Optional[str] = None
    last_suggested_item: Optional[str] = None
    expected_user_reply: Optional[str] = None
    awaiting_confirmation: Optional[str] = None
    last_intent: Optional[str] = None
    last_user_text: Optional[str] = None
    last_response_type: Optional[str] = None

    # session identity / onboarding
    session_user_id: Optional[str] = None
    session_user_name: Optional[str] = None
    awaiting_name: bool = False
    name_prompt_done: bool = False
    identity_confidence: float = 0.0
    current_face_track_id: Optional[int] = None

    # new name-confirmation flow
    candidate_user_name: Optional[str] = None
    awaiting_name_confirmation: bool = False


def reset_name_flow(ctx: DialogueContext) -> None:
    ctx.awaiting_name = False
    ctx.awaiting_name_confirmation = False
    ctx.candidate_user_name = None
    ctx.pending_question = None
    ctx.expected_user_reply = None
    ctx.last_response_type = None


def reset_conversation_flow(ctx: DialogueContext) -> None:
    ctx.pending_question = None
    ctx.last_followup = None
    ctx.expected_user_reply = None
    ctx.awaiting_confirmation = None
    ctx.last_response_type = None
    ctx.active_thread = None
    ctx.active_mode = None
    ctx.active_entity = None
    ctx.last_system_action = None
    ctx.last_suggested_item = None
    ctx.last_intent = None
    ctx.last_user_text = None


def bind_session_user(
    ctx: DialogueContext,
    user_id: str,
    user_name: str,
    identity_confidence: float = 1.0,
    face_track_id: Optional[int] = None,
) -> None:
    ctx.session_user_id = user_id
    ctx.session_user_name = user_name
    ctx.identity_confidence = float(identity_confidence)
    ctx.current_face_track_id = face_track_id

    ctx.awaiting_name = False
    ctx.awaiting_name_confirmation = False
    ctx.candidate_user_name = None
    ctx.name_prompt_done = False

    ctx.pending_question = None
    ctx.expected_user_reply = None
    ctx.last_response_type = "identity_bound"


def mark_name_prompt_issued(ctx: DialogueContext) -> None:
    ctx.awaiting_name = True
    ctx.awaiting_name_confirmation = False
    ctx.candidate_user_name = None
    ctx.name_prompt_done = True
    ctx.pending_question = "ask_name"
    ctx.expected_user_reply = "slot_value"
    ctx.last_response_type = "identity_onboarding"


def mark_name_candidate(ctx: DialogueContext, candidate_name: str) -> None:
    ctx.awaiting_name = False
    ctx.awaiting_name_confirmation = True
    ctx.candidate_user_name = candidate_name
    ctx.pending_question = "confirm_name"
    ctx.expected_user_reply = "confirm_or_decline"
    ctx.last_response_type = "identity_name_confirmation"


def request_name_retry(ctx: DialogueContext) -> None:
    ctx.awaiting_name = True
    ctx.awaiting_name_confirmation = False
    ctx.candidate_user_name = None
    ctx.pending_question = "ask_name"
    ctx.expected_user_reply = "slot_value"
    ctx.last_response_type = "identity_onboarding_retry"


def set_active_mode_from_response(ctx: DialogueContext, followup_question: Optional[str]) -> None:
    q = (followup_question or "").lower().strip()

    if not q:
        return

    if "story" in q or "adventure" in q or "treasure hunt" in q:
        ctx.active_mode = "creative"
        ctx.active_thread = "creative"
        return

    if "subject" in q or "topic" in q or "practice questions" in q:
        ctx.active_mode = "guidance"
        ctx.active_thread = "guidance"
        return

    if "comfort" in q or "small step" in q or "how are you feeling" in q:
        ctx.active_mode = "emotional"
        ctx.active_thread = "emotional"
        return

    if "short answer" in q or "detailed explanation" in q or "deeper explanation" in q:
        ctx.active_mode = "information"
        ctx.active_thread = "information"
        return

    if "which one feels easiest" in q:
        ctx.active_mode = "emotional"
        ctx.active_thread = "self_regulation"
        return


def update_context_after_response(ctx: DialogueContext, followup_question: Optional[str]):
    if not followup_question:
        ctx.last_followup = None
        ctx.pending_question = None
        ctx.expected_user_reply = None
        return

    ctx.last_followup = followup_question
    q = followup_question.lower().strip()

    # infer active mode first
    set_active_mode_from_response(ctx, followup_question)

    # identity onboarding
    if "what should i call you" in q or "what is your name" in q:
        ctx.pending_question = "ask_name"
        ctx.awaiting_name = True
        ctx.awaiting_name_confirmation = False
        ctx.candidate_user_name = None
        ctx.name_prompt_done = True
        ctx.expected_user_reply = "slot_value"
        ctx.last_response_type = "identity_onboarding"
        return

    if "is that correct" in q and "i heard" in q:
        ctx.pending_question = "confirm_name"
        ctx.awaiting_name = False
        ctx.awaiting_name_confirmation = True
        ctx.expected_user_reply = "confirm_or_decline"
        ctx.last_response_type = "identity_name_confirmation"
        return

    # emotional support fork
    if "just comfort" in q and "small step" in q:
        ctx.pending_question = "comfort_or_plan"
        ctx.expected_user_reply = "option_select"
        ctx.last_response_type = "comfort_or_guidance"
        ctx.active_mode = "emotional"
        ctx.active_thread = "emotional"
        return

    # factual/information fork
    if "short answer" in q and "deeper explanation" in q:
        ctx.pending_question = "info_depth"
        ctx.expected_user_reply = "option_select"
        ctx.last_response_type = "information_choice"
        ctx.active_mode = "information"
        ctx.active_thread = "information"
        return

    if "short answer" in q and "detailed explanation" in q:
        ctx.pending_question = "info_depth"
        ctx.expected_user_reply = "option_select"
        ctx.last_response_type = "information_choice"
        ctx.active_mode = "information"
        ctx.active_thread = "information"
        return

    # study/guidance barrier clarification
    if "confusion" in q and "stress" in q and "motivation" in q:
        ctx.pending_question = "clarify_barrier"
        ctx.expected_user_reply = "option_select"
        ctx.last_response_type = "guidance_barrier"
        ctx.active_mode = "guidance"
        ctx.active_thread = "guidance"
        return

    # slot filling
    if "which subject" in q or "subject are you working on" in q:
        ctx.pending_question = "slot_subject"
        ctx.expected_user_reply = "slot_value"
        ctx.last_response_type = "slot_fill_subject"
        ctx.active_mode = "guidance"
        ctx.active_thread = "guidance"
        return

    if "which topic" in q or "topic feels hardest" in q:
        ctx.pending_question = "slot_topic"
        ctx.expected_user_reply = "slot_value"
        ctx.last_response_type = "slot_fill_topic"
        ctx.active_mode = "guidance"
        ctx.active_thread = "guidance"
        return

    # practice questions confirmation
    if "practice questions" in q:
        ctx.pending_question = "practice_questions"
        ctx.awaiting_confirmation = "practice_questions"
        ctx.expected_user_reply = "confirm_or_decline"
        ctx.last_response_type = "practice_question_confirmation"
        ctx.active_mode = "guidance"
        ctx.active_thread = "guidance"
        return

    # self-regulation options
    if "which one feels easiest" in q:
        ctx.pending_question = "mood_reset_choice"
        ctx.expected_user_reply = "option_select"
        ctx.last_response_type = "self_regulation_choice"
        ctx.active_mode = "emotional"
        ctx.active_thread = "self_regulation"
        return

    # creative flow
    if "what kind of story" in q or "what kind of adventure" in q:
        ctx.pending_question = "creative_followup"
        ctx.expected_user_reply = "free_reply"
        ctx.last_response_type = "creative_followup"
        ctx.active_mode = "creative"
        ctx.active_thread = "creative"
        return

    if "treasure" in q or "magical forest" in q or "king" in q or "queen" in q:
        ctx.pending_question = "creative_followup"
        ctx.expected_user_reply = "free_reply"
        ctx.last_response_type = "creative_followup"
        ctx.active_mode = "creative"
        ctx.active_thread = "creative"
        return

    # generic fallback
    ctx.pending_question = "generic"
    ctx.expected_user_reply = "free_reply"
    ctx.last_response_type = "generic"
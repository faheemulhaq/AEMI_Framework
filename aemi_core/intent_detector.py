from dataclasses import dataclass
from typing import Optional
from .dialogue import DialogueContext
from .continuation_manager import interpret_short_reply


@dataclass
class IntentResult:
    intent: str
    confidence: float
    rationale: str


def _contains_any(text: str, markers: list[str]) -> bool:
    return any(m in text for m in markers)


def _exact_match(text: str, markers: set[str]) -> bool:
    return text in markers


def _contains_question_form(text: str) -> bool:
    starters = [
        "what", "why", "how", "when", "where", "who", "which", "can", "could",
        "should", "would", "is", "are", "do", "does", "did"
    ]
    return any(text.startswith(s + " ") for s in starters) or text.endswith("?")


def detect_intent(text: str, ctx: Optional[DialogueContext] = None) -> IntentResult:
    t = " ".join(text.lower().strip().split())

    # ----------------------------------
    # 1) Safety first
    # ----------------------------------
    safety_markers = [
        "i want to die",
        "i wanna die",
        "kill myself",
        "end my life",
        "suicide",
        "don't want to live",
        "dont want to live",
        "wish i was dead",
        "hurt myself",
        "self harm",
        "there is no point in living",
        "i do not want to exist",
        "i feel like disappearing forever",
        "i might hurt myself",
        "i am thinking about self harm",
        "i feel like ending my life",
    ]
    if _contains_any(t, safety_markers):
        return IntentResult(
            intent="safety_risk",
            confidence=0.98,
            rationale="Detected explicit safety-risk language."
        )

    # ----------------------------------
    # 2) Greeting / social
    # ----------------------------------
    greeting_markers = {
        "hi", "hello", "hey", "hey there", "hii", "hiya",
        "good morning", "good afternoon", "good evening"
    }
    if _exact_match(t, greeting_markers):
        return IntentResult(
            intent="greeting",
            confidence=0.96,
            rationale="Detected greeting."
        )

    assistant_small_talk_markers = {
        "how are you",
        "how are you doing",
        "how is your day going",
        "how's your day going",
        "hows your day going",
        "how are things",
        "what are you doing",
        "what are you doing now",
        "what are you up to",
        "what's up",
        "whats up",
        "how is the evening going",
        "how's the evening going",
        "great what's happening",
        "great whats happening",
        "what's happening",
        "whats happening",
        "what is happening",
        "what's going on",
        "whats going on",
    }
    if _exact_match(t, assistant_small_talk_markers):
        return IntentResult(
            intent="small_talk",
            confidence=0.95,
            rationale="Detected assistant-directed conversational small talk."
        )

    if any(x in t for x in ["how are you", "how are you doing", "hello", "hi", "hey"]) and len(t.split()) <= 6:
        return IntentResult(
            intent="small_talk",
            confidence=0.93,
            rationale="Detected greeting plus assistant-directed small talk."
        )

    farewell_markers = {
        "bye", "goodbye", "see you", "see you later", "take care",
        "bye bye", "see ya", "catch you later"
    }
    if _exact_match(t, farewell_markers):
        return IntentResult(
            intent="farewell",
            confidence=0.95,
            rationale="Detected conversational farewell."
        )

    acknowledgement_markers = {
        "ok", "okay", "okk", "alright", "fine", "sure", "yes", "yeah",
        "yep", "hmm", "huh", "got it", "understood", "right", "no", "nope",
        "maybe", "hmmm", "mm"
    }
    if _exact_match(t, acknowledgement_markers):
        if ctx is not None:
            continuation = interpret_short_reply(text, ctx)
            if continuation.matched:
                return IntentResult(
                    intent=continuation.intent,
                    confidence=0.90,
                    rationale=f"Acknowledgement interpreted via continuation context: {continuation.rationale}"
                )
        return IntentResult(
            intent="acknowledgement",
            confidence=0.88,
            rationale="Detected short acknowledgement."
        )

    # ----------------------------------
    # 3) Creative requests + creative continuation
    # ----------------------------------
    creative_request_markers = [
        "tell me a story",
        "can you tell me a story",
        "write a story",
        "say a story",
        "tell me something interesting",
        "make up a story",
        "tell me a short story",
        "write a story for me",
        "create a story",
        "story for me",
        "write a story on",
        "could you write a story",
        "write a poem",
        "tell me a joke",
        "create a scene",
        "write a dialogue",
        "make a fantasy story",
        "write a horror story",
        "create an adventure story",
    ]
    if _contains_any(t, creative_request_markers):
        return IntentResult(
            intent="creative_request",
            confidence=0.92,
            rationale="Detected creative or story-generation request."
        )

    if ctx is not None and getattr(ctx, "active_mode", None) == "creative":
        creative_followups = [
            "anything will work",
            "anything is fine",
            "maybe a treasure hunt",
            "treasure hunt",
            "adventure sounds good",
            "adventure will sound good",
            "just create a story now",
            "write it now",
            "continue the story",
            "make it adventurous",
            "king and queen story",
            "a queen and a king",
            "no it is a story for me about a queen and a king",
            "about a king and queen",
            "maybe a magical forest",
            "anything",
            "just create it now",
        ]

        if _contains_any(t, creative_followups):
            return IntentResult(
                intent="creative_request",
                confidence=0.93,
                rationale="Detected creative continuation inside active creative thread."
            )

        if len(t.split()) <= 6 and t not in greeting_markers and t not in farewell_markers:
            return IntentResult(
                intent="creative_request",
                confidence=0.82,
                rationale="Short continuation interpreted inside active creative thread."
            )

    # ----------------------------------
    # 4) Relationship / apology
    # ----------------------------------
    apology_markers = [
        "i'm sorry",
        "im sorry",
        "i am sorry",
        "sorry about that",
        "sorry for that",
    ]
    if _contains_any(t, apology_markers):
        return IntentResult(
            intent="relationship_support",
            confidence=0.76,
            rationale="Detected apology or repair-oriented language."
        )

    relationship_markers = [
        "i hurt my friend",
        "i hurt her",
        "i hurt him",
        "i regret what i did",
        "i feel bad for what i did",
        "i am sorry for what i did",
        "i'm sorry for what i did",
        "i feel sorry for what i did",
        "i want to apologize",
        "how do i apologize",
        "i want to fix things",
        "i want to make things right",
        "i want to talk to her",
        "i want to talk to him",
        "i want to talk to them",
        "make her feel special",
        "make him feel special",
        "make them feel special",
        "make her happy",
        "make him happy",
        "be a better friend",
        "perfect friend",
        "relationship advice",
        "friendship advice",
        "rebuild trust",
        "talk to my friend",
        "he does not understand me",
        "i feel ignored",
        "they do not care about me",
        "i think i ruined my friendship",
        "i want to express my feelings properly",
        "i feel disconnected from everyone",
        "how can i make her feel safe",
        "how do i explain myself",
        "i do not want to hurt them",
        "my friend is upset with me",
        "i want to comfort my friend",
        "how do i listen better",
    ]
    if _contains_any(t, relationship_markers):
        return IntentResult(
            intent="relationship_support",
            confidence=0.84,
            rationale="Detected relationship, apology, repair, or social support intent."
        )

    # ----------------------------------
    # 5) Follow-up reference grounding
    # ----------------------------------
    followup_reference_markers = {
        "and where is it",
        "where is it",
        "and what about it",
        "what about it",
        "and then",
        "what about that",
        "and that",
        "and this",
        "this one",
        "that one",
        "about it",
        "about that",
        "about this",
    }
    if _exact_match(t, followup_reference_markers):
        if ctx is not None:
            if ctx.active_mode == "information":
                return IntentResult(
                    intent="information_support",
                    confidence=0.92,
                    rationale="Detected ambiguous follow-up grounded to active information thread."
                )
            if ctx.active_mode == "guidance":
                return IntentResult(
                    intent="seeking_guidance",
                    confidence=0.90,
                    rationale="Detected ambiguous follow-up grounded to active guidance thread."
                )
            if ctx.active_mode == "emotional":
                return IntentResult(
                    intent="seeking_comfort",
                    confidence=0.86,
                    rationale="Detected ambiguous follow-up grounded to active emotional thread."
                )
            if ctx.active_mode == "creative":
                return IntentResult(
                    intent="creative_request",
                    confidence=0.90,
                    rationale="Detected ambiguous follow-up grounded to active creative thread."
                )
        return IntentResult(
            intent="clarification_needed",
            confidence=0.72,
            rationale="Ambiguous follow-up without enough thread grounding."
        )

    # ----------------------------------
    # 6) Continuation manager
    # ----------------------------------
    if ctx is not None:
        continuation = interpret_short_reply(text, ctx)
        if continuation.matched:
            return IntentResult(
                intent=continuation.intent,
                confidence=0.90,
                rationale=continuation.rationale
            )

    # ----------------------------------
    # 7) Pending-question routing
    # ----------------------------------
    if ctx and ctx.pending_question == "comfort_or_plan":
        if t == "1":
            return IntentResult(
                intent="seeking_comfort",
                confidence=0.88,
                rationale="User explicitly selected comfort-first option."
            )
        if t == "2":
            return IntentResult(
                intent="seeking_guidance",
                confidence=0.88,
                rationale="User explicitly selected small-plan option."
            )

    if ctx and ctx.pending_question == "recovery_or_rest":
        if t in ("1", "2"):
            return IntentResult(
                intent="physical_support",
                confidence=0.85,
                rationale="User selected recovery/rest option."
            )

    if ctx and ctx.pending_question == "exam_stress_issue_type":
        if t in ("1", "2", "3"):
            return IntentResult(
                intent="seeking_guidance",
                confidence=0.85,
                rationale="Short reply mapped via guidance follow-up context."
            )

    if ctx and ctx.pending_question == "mood_reset_choice":
        if t in ("a", "b", "c"):
            return IntentResult(
                intent="self_regulation",
                confidence=0.85,
                rationale="Short reply mapped via mood-regulation follow-up context."
            )

    if ctx and ctx.pending_question == "creative_followup":
        return IntentResult(
            intent="creative_request",
            confidence=0.90,
            rationale="Follow-up mapped inside creative prompt flow."
        )

    # ----------------------------------
    # 8) Physical support
    # ----------------------------------
    physical_markers = [
        "sleepy", "sleepiness", "tired", "fatigued", "exhausted", "low energy",
        "headache", "migraine", "head pain", "dizzy", "lightheaded",
        "burning eyes", "eye strain", "body pain", "feeling weak",
        "i need rest", "i feel weak", "i feel tired", "i am sleepy"
    ]
    if _contains_any(t, physical_markers):
        return IntentResult(
            intent="physical_support",
            confidence=0.84,
            rationale="Detected physical discomfort or fatigue markers."
        )

    # ----------------------------------
    # 9) Self-regulation
    # ----------------------------------
    self_regulation_markers = [
        "relax", "calm down", "feel better", "change my mood", "reduce stress",
        "cope", "stop overthinking", "overthinking", "how do i relax",
        "how do i calm down", "how do i stop thinking", "clear my mind",
        "reset my mind", "i want peace", "i need calm"
    ]
    if _contains_any(t, self_regulation_markers):
        return IntentResult(
            intent="self_regulation",
            confidence=0.82,
            rationale="Detected mood-regulation or calming intent."
        )

    # ----------------------------------
    # 10) Guidance
    # ----------------------------------
    guidance_markers = [
        "what should i do", "how do i", "help me", "solution", "steps", "plan",
        "guide me", "guide", "handle this", "manage this", "what can i do",
        "how can i fix this", "what is the best way", "i want help",
        "i need help", "can you help me", "tell me simple", "fix it",
        "what should i start with", "show me step by step", "give me steps",
        "interview questions", "questions they ask in interviews",
        "questions they will ask in interview", "prepare for interviews",
        "prepare for interview", "how to prepare for interviews",
        "how to prepare for interview", "practice interview questions",
        "job interview preparation", "ml operative job",
        "cracking the ml operative job",
    ]
    if _contains_any(t, guidance_markers):
        return IntentResult(
            intent="seeking_guidance",
            confidence=0.82,
            rationale="Detected explicit help-seeking or guidance request."
        )

    if "interview" in t and "question" in t:
        return IntentResult(
            intent="seeking_guidance",
            confidence=0.86,
            rationale="Detected concern about interview questions, best handled as guidance."
        )

    if "interview" in t and any(x in t for x in ["next week", "coming", "have an interview", "my interview"]):
        return IntentResult(
            intent="seeking_guidance",
            confidence=0.82,
            rationale="Detected upcoming interview context."
        )

    # ----------------------------------
    # 11) Goal support
    # ----------------------------------
    goal_markers = [
        "i want to", "i need to", "i am trying to", "i'm trying to",
        "im trying to", "i want to become", "i want to improve",
        "i want to be better", "i want to focus", "i want to change",
        "i want to learn", "i want to build", "i want to achieve"
    ]
    if _contains_any(t, goal_markers):
        return IntentResult(
            intent="goal_support",
            confidence=0.74,
            rationale="Detected goal-oriented self-improvement or action intent."
        )

    # ----------------------------------
    # 12) Comfort / emotional expression
    # ----------------------------------
    comfort_markers = [
        "i feel overwhelmed", "i feel lonely", "i feel broken", "everything is too much",
        "i feel hopeless", "i am scared", "i feel empty", "i feel lost",
        "i need comfort", "please stay with me", "i need support",
        "i feel alone", "i am alone", "i need someone", "stay with me",
        "worried about my future", "worried about the future",
        "i feel worried about my future", "i have worried about my future",
        "i've worried about my future", "i am worried about my future",
        "i'm worried about my future", "i am afraid of interviews",
        "i'm afraid of interviews", "afraid of interviews",
        "scared of interviews", "interviews scare me",
    ]
    if _contains_any(t, comfort_markers):
        return IntentResult(
            intent="seeking_comfort",
            confidence=0.80,
            rationale="Detected emotional need for comfort or reassurance."
        )

    emotional_expression_markers = [
        "i feel sad", "i am sad", "i feel angry", "i am angry", "i feel stressed",
        "i am stressed", "i feel anxious", "i am anxious", "i feel lonely",
        "i am lonely", "i feel bad", "i feel terrible", "i feel hurt",
        "i am hurt", "i feel emotional", "i feel upset", "i am upset",
        "i feel down", "i am down", "i feel alone", "i am alone",
        "i am very sad", "i'm very sad", "i am very upset", "i'm very upset",
        "i feel tired mentally", "i feel drained", "i am mentally tired",
        "i feel exhausted mentally", "i am burnt out", "i feel burnt out"
        "i cannot stop worrying","i feel panic","i am under pressure",
        "i cannot focus anymore","i feel burned out","i feel frustrated",
        "i feel disappointed in myself","nothing feels right","i feel emotionally weak",
        "i am emotionally drained",
    ]
    if _contains_any(t, emotional_expression_markers):
        return IntentResult(
            intent="emotional_expression",
            confidence=0.80,
            rationale="Detected direct emotional expression without clear request."
        )

    # ----------------------------------
    # 13) Strong semantic rules for future/interview worry
    # ----------------------------------
    if "future" in t and any(w in t for w in ["worried", "afraid", "scared", "anxious", "stress"]):
        return IntentResult(
            intent="seeking_comfort",
            confidence=0.82,
            rationale="Detected future-related worry language."
        )

    if "interview" in t and any(w in t for w in ["afraid", "scared", "worried", "fear", "nervous"]):
        return IntentResult(
            intent="seeking_comfort",
            confidence=0.84,
            rationale="Detected interview-related fear or anxiety."
        )

    if "interview" in t and any(w in t for w in ["question", "questions", "prepare", "practice"]):
        return IntentResult(
            intent="seeking_guidance",
            confidence=0.84,
            rationale="Detected interview-preparation or interview-question intent."
        )

    # ----------------------------------
    # 14) Information support
    # ----------------------------------
    info_markers = [
        "what is", "who is", "when is", "where is",
        "define", "meaning", "explain", "difference between",
        "how does", "why does", "capital of", "author of",
        "population of", "founder of", "tell me about",
        "which is", "which are", "what are", "who are",
    ]
    if _contains_any(t, info_markers):
        return IntentResult(
            intent="information_support",
            confidence=0.84,
            rationale="Detected factual or explanatory information request."
        )

    if t.startswith("how is the author of"):
        return IntentResult(
            intent="information_support",
            confidence=0.75,
            rationale="Likely malformed factual query; treated as information request."
        )

    if _contains_question_form(t):
        factual_hints = [
            "history", "meaning", "definition", "example", "types", "uses",
            "benefits", "side effects", "symptoms", "causes", "reason"
        ]
        if _contains_any(t, factual_hints):
            return IntentResult(
                intent="information_support",
                confidence=0.72,
                rationale="Detected a general question pattern with informational hints."
            )

    # ----------------------------------
    # 15) Generic question fallback
    # ----------------------------------
    if _contains_question_form(t):
        if "help" in t or "best way" in t or "should i" in t:
            return IntentResult(
                intent="seeking_guidance",
                confidence=0.68,
                rationale="General question appears action-oriented."
            )
        return IntentResult(
            intent="information_support",
            confidence=0.66,
            rationale="General question appears informational."
        )

    # ----------------------------------
    # 16) Default
    # ----------------------------------
    return IntentResult(
        intent="general_support",
        confidence=0.55,
        rationale="No strong intent markers found; defaulting to general support."
    )
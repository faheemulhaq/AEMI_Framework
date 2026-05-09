import os
import time
import json
import hashlib
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
from urllib import request, error

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

print("[HF DEBUG] Loading env from:", PROJECT_ROOT / ".env")
print("[HF DEBUG] Root .env exists:", (PROJECT_ROOT / ".env").exists())


@dataclass(frozen=True)
class ResponderStats:
    latency_ms: float
    used_fallback: bool
    model: str
    response_chars: int


class HuggingFaceResponder:
    """
    Hybrid responder for AEMI.

    Priority:
    1. Hugging Face API
    2. Local Ollama
    3. Smart rule-based fallback
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        request_timeout: float = 3.0,
        max_retries: int = 0,
        enable_cache: bool = True,
        cache_size: int = 128,
        ollama_model: str = "llama3.2",
        ollama_url: str = "http://127.0.0.1:11434/api/generate",
        enable_ollama: bool = True,
        failure_threshold: int = 3,
    ):
        token = os.getenv("HF_TOKEN")
        print("[HF DEBUG] Token loaded:", bool(token))
        if token:
            print("[HF DEBUG] Token prefix:", token[:8])
            print("[HF DEBUG] Token suffix:", token[-6:])

        self.client = InferenceClient(token=token, timeout=request_timeout)
        self.model = model
        self.request_timeout = float(request_timeout)
        self.max_retries = int(max_retries)

        self.enable_cache = bool(enable_cache)
        self.cache_size = int(cache_size)
        self._cache: dict[str, str] = {}

        self.enable_ollama = bool(enable_ollama)
        self.ollama_model = str(ollama_model)
        self.ollama_url = str(ollama_url)

        self.failure_count = 0
        self.failure_threshold = int(failure_threshold)
        self.offline_mode = False

        self.last_stats: Optional[ResponderStats] = None

    @staticmethod
    def _safe_text(value: Optional[str], default: str = "None") -> str:
        if value is None:
            return default
        value = str(value).strip()
        return value if value else default

    @staticmethod
    def _wiki_available(wikipedia_context: str) -> bool:
        return isinstance(wikipedia_context, str) and wikipedia_context.startswith("Wikipedia title:")

    @staticmethod
    def _memory_available(memory_context: str) -> bool:
        if not isinstance(memory_context, str):
            return False
        lowered = memory_context.lower()
        return (
            ("relevant confirmed memory:" in lowered or "confirmed long-term memory:" in lowered)
            and "none" not in lowered
        )

    @staticmethod
    def _clean_output(text: str) -> str:
        if not text:
            return ""

        cleaned = text.strip()

        banned_prefixes = [
            "assistant:",
            "response:",
            "aemi response:",
            "qwen response:",
        ]
        lower_cleaned = cleaned.lower()
        for prefix in banned_prefixes:
            if lower_cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
                break

        while "\n\n\n" in cleaned:
            cleaned = cleaned.replace("\n\n\n", "\n\n")

        cleaned = " ".join(cleaned.split())
        return cleaned.strip()

    @staticmethod
    def _truncate_context(text: str, max_chars: int) -> str:
        text = str(text or "").strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."

    @staticmethod
    def _normalize_for_match(text: str) -> str:
        return " ".join((text or "").strip().lower().split())

    def _is_short_turn(self, user_text: str) -> bool:
        t = self._normalize_for_match(user_text)
        if not t:
            return True
        return t in {
            "hi", "hello", "hey", "thanks", "thank you",
            "ok", "okay", "bye", "yes", "no", "maybe",
            "hmm", "mm", "hmmm",
        }

    def _is_fast_turn(self, user_text: str) -> bool:
        t = self._normalize_for_match(user_text)
        if not t:
            return True

        words = t.split()
        if "?" in t:
            return False

        fast_exact = {
            "hi", "hello", "hey", "thanks", "thank you", "bye",
            "ok", "okay", "yes", "no", "maybe", "hmm", "mm",
            "good", "very good", "alright", "sure",
        }
        if t in fast_exact:
            return True

        if len(words) <= 2 and t not in {
            "how are", "tell me", "help me", "explain this",
        }:
            return True

        return False

    @staticmethod
    def _make_cache_key(
        user_text: str,
        recommended_action: str,
        user_need: str,
        tone: str,
        style: str,
        wikipedia_context: str,
        memory_context: str,
    ) -> str:
        raw = "||".join([
            str(user_text or ""),
            str(recommended_action or ""),
            str(user_need or ""),
            str(tone or ""),
            str(style or ""),
            str(wikipedia_context or ""),
            str(memory_context or ""),
        ])
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        if not self.enable_cache:
            return None
        return self._cache.get(key)

    def _cache_set(self, key: str, value: str) -> None:
        if not self.enable_cache:
            return
        if len(self._cache) >= self.cache_size:
            oldest = next(iter(self._cache))
            self._cache.pop(oldest, None)
        self._cache[key] = value

    @staticmethod
    def _humanize_output(text: str, tone: str, style: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        tone_l = (tone or "").lower()
        style_l = (style or "").lower()
        lowered = text.lower()

        repetitive_openers = [
            "it's okay to feel that way.",
            "it’s okay to feel that way.",
            "i understand.",
            "i hear you.",
        ]

        if any(lowered.startswith(x) for x in repetitive_openers):
            if "step" in lowered or "let's" in lowered or "let’s" in lowered:
                pass
            elif tone_l in {"calm_support", "calm, warm, grounding"}:
                text = "That makes sense. " + text.split(".", 1)[-1].strip()
            else:
                text = "I get that. " + text.split(".", 1)[-1].strip()

        if tone_l in {"calm_support", "calm, warm, grounding"} and not text.lower().startswith(
            ("that makes sense", "i get that", "i understand", "that sounds", "i can see")
        ):
            text = "That makes sense. " + text

        if "clear_fact_first" in style_l:
            text = text.replace("Well, ", "").replace("So, ", "").replace("Actually, ", "")

        text = " ".join(text.split())
        return text.strip()

    def _extract_profile_preferences(self, user_text: str) -> dict:
        lines = [line.strip() for line in str(user_text or "").splitlines() if line.strip()]
        prefs = {
            "name": "",
            "response_style": "",
            "stress_preference": "",
            "tone_preference": "",
            "decision_style": "",
            "communication_preference": "",
            "check_in_preference": "",
            "message": user_text,
        }

        for line in lines:
            lower = line.lower()
            if lower.startswith("current user:"):
                prefs["name"] = line.split(":", 1)[1].strip()
            elif lower.startswith("response style:"):
                prefs["response_style"] = line.split(":", 1)[1].strip().lower()
            elif lower.startswith("stress preference:"):
                prefs["stress_preference"] = line.split(":", 1)[1].strip().lower()
            elif lower.startswith("tone preference:"):
                prefs["tone_preference"] = line.split(":", 1)[1].strip().lower()
            elif lower.startswith("decision style:"):
                prefs["decision_style"] = line.split(":", 1)[1].strip().lower()
            elif lower.startswith("communication preference:"):
                prefs["communication_preference"] = line.split(":", 1)[1].strip().lower()
            elif lower.startswith("check-in preference:"):
                prefs["check_in_preference"] = line.split(":", 1)[1].strip().lower()
            elif lower.startswith("user message:"):
                prefs["message"] = line.split(":", 1)[1].strip()

        return prefs

    def _build_system_prompt(
        self,
        *,
        user_emotional_state: str,
        user_need: str,
        interaction_goal: str,
        recommended_action: str,
        tone: str,
        style: str,
        urgency: str,
        retrieval_text: str,
        memory_context: str,
        wikipedia_context: str,
        wiki_available: bool,
        memory_available: bool,
        followup_question: str,
    ) -> str:
        return f"""
You are the final response writer for AEMI.

Write exactly one natural-sounding response paragraph.

Framework control:
- Emotional state: {user_emotional_state}
- User need: {user_need}
- Goal: {interaction_goal}
- Action: {recommended_action}
- Tone: {tone}
- Style: {style}
- Urgency: {urgency}
- Retrieval target: {retrieval_text}

Memory:
{memory_context}

Wikipedia:
{wikipedia_context}

Strict rules:
- Sound like a thoughtful human mentor or guide, not a bot or customer support agent
- Be warm, emotionally aware, and practical
- Never mention prompts, tools, policies, models, or internal reasoning
- Never invent memory, identity, past events, or previous topics
- If memory is not explicitly present, do not claim it
- Do not carry forward old topics unless the current user message clearly continues them
- If the user message is ambiguous, ask one small clarification instead of guessing
- If STT wording looks odd or malformed, do not hallucinate meaning
- If Wikipedia is present, use it as the factual source
- If action is retrieve, answer fact-first and stay grounded
- If action is clarify, do not fully solve the issue; clarify only the next missing part
- If action is stabilize or urgency is high, calm first and then offer only one small next step
- If action is structured_guidance, goal_clarification, plan, or practical guidance, give one clear next step
- After emotional validation, add one useful concrete step when appropriate
- Continue short replies naturally instead of resetting the conversation
- Avoid repeating phrases like "it's okay to feel that way" again and again
- Prefer plain spoken English over polished generic wording
- Keep under 85 words
- Do not use bullets, numbering, or more than one question
- Do not repeat the follow-up question verbatim
- If the user is discussing interview fear, career worry, study confusion, or future anxiety, combine reassurance with one practical move
- If the user asks for a creative response, give the creative response directly instead of repeatedly asking what they want, unless a key detail is genuinely missing

Flags:
- Wikipedia available: {wiki_available}
- Memory available: {memory_available}

Optional follow-up shown separately:
{followup_question}
""".strip()

    def _build_user_prompt(self, user_text: str) -> str:
        return f"""
User message:
{user_text}

Write one concise, natural response that matches the framework decision exactly.
""".strip()

    def _fallback_response(
        self,
        *,
        user_text: str,
        recommended_action: str,
        user_need: str,
        urgency: str,
        wikipedia_context: str,
        followup_question: str,
    ) -> str:
        prefs = self._extract_profile_preferences(user_text)
        raw_user_text = self._safe_text(prefs.get("message"), "")
        short_text = self._normalize_for_match(raw_user_text)

        recommended_action = self._safe_text(recommended_action, "None").lower()
        user_need = self._safe_text(user_need, "None").lower()
        urgency = self._safe_text(urgency, "None").lower()
        followup_question = self._safe_text(followup_question, "None")

        user_name = prefs.get("name", "").strip()
        response_style = prefs.get("response_style", "").strip().lower()
        stress_preference = prefs.get("stress_preference", "").strip().lower()
        tone_preference = prefs.get("tone_preference", "").strip().lower()
        decision_style = prefs.get("decision_style", "").strip().lower()

        name_prefix = f"{user_name}, " if user_name else ""

        if short_text in {"hi", "hello", "hey", "hey there"}:
            return f"Hi {user_name}." if user_name else "Hi."

        if short_text in {"how are you", "how are you?"}:
            return "I’m doing well and I’m here with you. What’s on your mind?"

        if short_text in {"let's go", "lets go", "start", "begin"}:
            return "I’m ready — tell me where you want to begin."

        if short_text in {"thanks", "thank you"}:
            return "You’re welcome."

        if short_text in {"bye", "goodbye"}:
            return "Take care."

        if short_text in {"ok", "okay", "yes", "no", "maybe", "hmm", "mm"}:
            if followup_question != "None":
                return "Alright — go ahead."
            return "I’m with you."

        if recommended_action == "retrieve" and self._wiki_available(wikipedia_context):
            lines = wikipedia_context.splitlines()
            summary_line = next((line for line in lines if line.lower().startswith("wikipedia summary:")), "")
            summary = summary_line.replace("Wikipedia summary:", "", 1).strip()
            if summary:
                return self._truncate_context(summary, 220)

        lowered = raw_user_text.lower()

        if "future" in lowered and any(w in lowered for w in ["worried", "afraid", "scared", "anxious", "stress"]):
            return f"{name_prefix}That sounds heavy. Let’s make it smaller — what is the one part of your future worrying you most right now?"

        if "interview" in lowered and any(w in lowered for w in ["afraid", "scared", "worried", "fear", "nervous"]):
            return f"{name_prefix}That makes sense. Interview fear is easier to handle when we break it down. Is it the questions, confidence, or not knowing what to expect?"

        if "interview" in lowered and any(w in lowered for w in ["question", "questions", "prepare", "practice"]):
            return f"{name_prefix}We can work on that. Start with three basics: tell me about yourself, your strengths, and one project you can explain clearly."

        if recommended_action == "clarify":
            if response_style == "short":
                return "I want to help properly — can you clarify that a little?"
            return "I want to help properly, so tell me the main part you want to focus on."

        if recommended_action == "validate":
            if stress_preference == "practical advice" or decision_style in {"direct solutions", "solutions"}:
                return f"{name_prefix}I hear you. Tell me the main part, and we’ll handle it step by step."
            return f"{name_prefix}That sounds real. Tell me the part that feels heaviest right now."

        if recommended_action in {"stabilize", "comfort_then_clarify", "validate_and_explore", "ground"} and urgency == "high":
            if tone_preference == "direct":
                return f"{name_prefix}This feels heavy right now. Let’s slow it down and handle one piece first."
            return f"{name_prefix}This sounds like a lot at once. Let’s slow it down and deal with just one part first."

        if recommended_action in {"structured_guidance", "goal_clarification", "plan"} or user_need == "practical_guidance":
            if response_style == "step-by-step":
                return f"{name_prefix}Let’s do this step by step and focus only on the next useful move."
            return f"{name_prefix}Let’s focus on the next useful step instead of the whole problem."

        if user_need == "emotional_support":
            if stress_preference == "motivation":
                return f"{name_prefix}I’m with you, and we’ll get through this one step at a time."
            return f"{name_prefix}I’m with you. Tell me what feels hardest right now."

        if recommended_action == "encourage":
            if response_style == "short":
                return "You’re moving in the right direction."
            return f"{name_prefix}You’re moving in the right direction. What part do you want to tackle first?"

        if len(raw_user_text.split()) <= 3:
            return "I’m with you — tell me a little more."

        return "I’m here with you. Tell me what you want help with first."

    def _call_ollama(self, prompt: str, temperature: float, max_tokens: int) -> str:
        if not self.enable_ollama:
            return ""

        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.ollama_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with request.urlopen(req, timeout=self.request_timeout) as resp:
            raw = resp.read().decode("utf-8")
            body = json.loads(raw)
            return str(body.get("response", "")).strip()

    def generate(
        self,
        user_text: str,
        brain,
        plan,
        response_context,
        retrieval_decision,
        memory_context: str = "Relevant confirmed memory: None",
        wikipedia_context: str = "Wikipedia grounding: None",
        followup_question: str | None = None,
    ) -> str:
        retrieval_text = self._safe_text(
            retrieval_decision.query
            if retrieval_decision and getattr(retrieval_decision, "should_retrieve", False)
            else None
        )

        user_emotional_state = self._safe_text(getattr(response_context, "user_emotional_state", None))
        user_need = self._safe_text(getattr(brain, "user_need", None))
        interaction_goal = self._safe_text(getattr(plan, "primary_goal", None))
        recommended_action = self._safe_text(getattr(brain, "recommended_action", None))
        tone = self._safe_text(getattr(brain, "tone", None))
        style = self._safe_text(getattr(brain, "style", None))
        urgency = self._safe_text(getattr(brain, "urgency", None))

        memory_context = self._truncate_context(
            self._safe_text(memory_context, "Relevant confirmed memory: None"),
            500,
        )
        wikipedia_context = self._truncate_context(
            self._safe_text(wikipedia_context, "Wikipedia grounding: None"),
            700,
        )
        followup_question = self._safe_text(followup_question, "None")
        user_text = self._truncate_context(self._safe_text(user_text), 700)

        wiki_available = self._wiki_available(wikipedia_context)
        memory_available = self._memory_available(memory_context)

        if self._is_short_turn(user_text) or self._is_fast_turn(user_text):
            start = time.monotonic()
            fallback = self._fallback_response(
                user_text=user_text,
                recommended_action=recommended_action,
                user_need=user_need,
                urgency=urgency,
                wikipedia_context=wikipedia_context,
                followup_question=followup_question,
            )
            fallback = self._humanize_output(fallback, tone, style)
            latency_ms = (time.monotonic() - start) * 1000.0
            self.last_stats = ResponderStats(
                latency_ms=latency_ms,
                used_fallback=True,
                model="fast_fallback",
                response_chars=len(fallback),
            )
            return fallback

        cache_key = self._make_cache_key(
            user_text=user_text,
            recommended_action=recommended_action,
            user_need=user_need,
            tone=tone,
            style=style,
            wikipedia_context=wikipedia_context,
            memory_context=memory_context,
        )
        cached = self._cache_get(cache_key)
        if cached:
            self.last_stats = ResponderStats(
                latency_ms=0.0,
                used_fallback=False,
                model="cache",
                response_chars=len(cached),
            )
            return cached

        system_prompt = self._build_system_prompt(
            user_emotional_state=user_emotional_state,
            user_need=user_need,
            interaction_goal=interaction_goal,
            recommended_action=recommended_action,
            tone=tone,
            style=style,
            urgency=urgency,
            retrieval_text=retrieval_text,
            memory_context=memory_context,
            wikipedia_context=wikipedia_context,
            wiki_available=wiki_available,
            memory_available=memory_available,
            followup_question=followup_question,
        )

        user_prompt = self._build_user_prompt(user_text)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if recommended_action == "retrieve":
            max_tokens = 95
            temperature = 0.10
            top_p = 0.85
        elif recommended_action in {"stabilize", "ground", "validate", "comfort_then_clarify"} or user_need in {
            "emotional_support", "supportive_understanding", "gentle_recovery_support"
        }:
            max_tokens = 85
            temperature = 0.22
            top_p = 0.90
        elif recommended_action in {"structured_guidance", "goal_clarification", "plan"} or user_need == "practical_guidance":
            max_tokens = 95
            temperature = 0.14
            top_p = 0.88
        else:
            max_tokens = 85
            temperature = 0.15
            top_p = 0.85

        start = time.monotonic()
        last_error = None

        if not self.offline_mode:
            for _ in range(self.max_retries + 1):
                try:
                    hf_call_start = time.monotonic()
                    completion = self.client.chat_completion(
                        model=self.model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                    )

                    if (time.monotonic() - hf_call_start) > self.request_timeout:
                        raise TimeoutError("HF call exceeded timeout")

                    text = None
                    if hasattr(completion, "choices") and completion.choices:
                        choice = completion.choices[0]
                        if hasattr(choice, "message") and hasattr(choice.message, "content"):
                            text = choice.message.content

                    cleaned = self._clean_output(self._safe_text(text, ""))
                    cleaned = self._humanize_output(cleaned, tone, style)
                    latency_ms = (time.monotonic() - start) * 1000.0

                    if cleaned:
                        self.failure_count = 0
                        self._cache_set(cache_key, cleaned)
                        self.last_stats = ResponderStats(
                            latency_ms=latency_ms,
                            used_fallback=False,
                            model=self.model,
                            response_chars=len(cleaned),
                        )
                        return cleaned

                    last_error = "empty_model_output"

                except Exception as e:
                    last_error = str(e)
                    self.failure_count += 1
                    if self.failure_count >= self.failure_threshold:
                        print("[HF] Switching to OFFLINE MODE")
                        self.offline_mode = True
                    break

        try:
            ollama_prompt = f"{system_prompt}\n\n{user_prompt}"
            ollama_text = self._call_ollama(
                prompt=ollama_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            ollama_text = self._clean_output(ollama_text)
            ollama_text = self._humanize_output(ollama_text, tone, style)

            if ollama_text:
                latency_ms = (time.monotonic() - start) * 1000.0
                self._cache_set(cache_key, ollama_text)
                self.last_stats = ResponderStats(
                    latency_ms=latency_ms,
                    used_fallback=False,
                    model=f"ollama:{self.ollama_model}",
                    response_chars=len(ollama_text),
                )
                return ollama_text

        except Exception as e:
            if last_error:
                last_error = f"{last_error} | Ollama: {e}"
            else:
                last_error = f"Ollama: {e}"

        fallback = self._fallback_response(
            user_text=user_text,
            recommended_action=recommended_action,
            user_need=user_need,
            urgency=urgency,
            wikipedia_context=wikipedia_context,
            followup_question=followup_question,
        )
        fallback = self._humanize_output(fallback, tone, style)

        latency_ms = (time.monotonic() - start) * 1000.0
        self.last_stats = ResponderStats(
            latency_ms=latency_ms,
            used_fallback=True,
            model="rule_fallback",
            response_chars=len(fallback),
        )

        print(f"\n[HuggingFaceResponder] fallback used: {last_error}")
        return fallback
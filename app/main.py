from pathlib import Path
from datetime import datetime
from uuid import uuid4
import time
import numpy as np
import cv2

from aemi_core.text_emotion_model import TextEmotionModel
from aemi_core.voice_emotion_model import VoiceEmotionModel
from aemi_core.video_emotion_model import VideoEmotionModel
from aemi_core.voice_activity import VoiceActivityDetector
from aemi_core.continuous_stream_manager import ContinuousStreamManager
from aemi_core.stt_manager import STTManager
from aemi_core.face_identity import FaceIdentityManager
from aemi_core.state_encoder import encode_state
from aemi_core.ppo_policy_wrapper import PPOPolicyWrapper

from aemi_core.fusion import confidence_weighted_fusion
from aemi_core.belief_state import build_belief_state
from aemi_core.intent_detector import detect_intent
from aemi_core.readiness import compute_readiness
from aemi_core.policy import decide_action
from aemi_core.interaction_planner import build_interaction_plan
from aemi_core.brain import make_brain_decision
from aemi_core.response_context_builder import build_response_context

from aemi_core.memory import (
    init_db,
    log_interaction,
    save_user_profile,
    load_user_profile,
    save_behavior_memory,
    get_user_psychology,
)
from aemi_core.memory_manager import MemoryManager
from aemi_core.adaptive_memory import AdaptiveMemory

from aemi_core.huggingface_responder import HuggingFaceResponder
from aemi_core.wikipedia_manager import WikipediaManager
from aemi_core.retrieval_manager import build_retrieval_decision
from aemi_core.web_search_manager import build_web_search_decision

from aemi_core.dialogue import (
    DialogueContext,
    update_context_after_response,
    bind_session_user,
)
from aemi_core.response_generator import generate_response
from aemi_core.safety import detect_crisis

from aemi_core.decision_state import build_decision_state
from aemi_core.contextual_action_learner import ContextualActionLearner
from aemi_core.reward_model import compute_turn_reward


TRACE_FILE = Path("data/logs/aemi_trace.txt")
LAST_USER_FILE = Path("data/logs/last_user.txt")


def append_trace(user_text: str, response: str) -> None:
    TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TRACE_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n[{datetime.now()}]\nUSER: {user_text}\nAEMI: {response}\n")


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak > 0:
        audio = audio / peak
    return audio.astype(np.float32, copy=False)


def ask_typed_input(prompt: str) -> str:
    print(f"\nAEMI: {prompt}")
    return input("> ").strip()


def clean_profile_value(value: str, default: str) -> str:
    v = " ".join((value or "").strip().split())
    if not v:
        return default

    lowered = v.lower()
    bad_values = {"a", "aa", "aaa", "al", "alla", "a;;", ";", "bothh"}
    if lowered in bad_values:
        return default

    return v


def looks_like_noisy_stt(text: str) -> bool:
    t = " ".join((text or "").strip().split()).lower()
    if not t:
        return True

    noisy_patterns = {
        "i should pop",
        "pop",
        "bam",
        "boom",
        "bounce",
        "quacky",
    }
    if t in noisy_patterns:
        return True

    words = t.split()
    if len(words) <= 2 and any(len(w) <= 2 for w in words):
        return True

    return False


def looks_like_ambiguous_info_query(text: str) -> bool:
    t = " ".join((text or "").strip().lower().split())

    exact_ambiguous = {
        "what are the plans for today",
        "what's happening",
        "whats happening",
        "what is happening",
        "what's going on",
        "whats going on",
    }
    if t in exact_ambiguous:
        return True

    weird_tokens = [
        "mission-letting",
        "machine-ladenning",
        "pop",
    ]
    if any(tok in t for tok in weird_tokens):
        return True

    return False


def collect_user_profile() -> dict:
    profile = {}

    profile["primary_support_mode"] = clean_profile_value(
        ask_typed_input("What should I help you with most often? (study / emotional support / planning / information / career)"),
        "information",
    )
    profile["response_style"] = clean_profile_value(
        ask_typed_input("How do you like responses? (short / detailed / step-by-step)"),
        "detailed",
    )
    profile["stress_preference"] = clean_profile_value(
        ask_typed_input("When you feel stressed, what helps most? (comfort / practical advice / motivation / quiet space)"),
        "practical advice",
    )
    profile["priority_topics"] = clean_profile_value(
        ask_typed_input("What topics matter most to you right now?"),
        "general growth",
    )
    profile["tone_preference"] = clean_profile_value(
        ask_typed_input("Do you want me to be more gentle or more direct?"),
        "balanced",
    )
    profile["decision_style"] = clean_profile_value(
        ask_typed_input("When you have a problem, do you prefer emotional support first or direct solutions?"),
        "direct solutions",
    )
    profile["stress_pattern"] = clean_profile_value(
        ask_typed_input("When stressed, do you overthink, shut down, get frustrated, or stay calm?"),
        "stay calm",
    )
    profile["motivation_style"] = clean_profile_value(
        ask_typed_input("What helps you move forward: encouragement, structure, accountability, or quiet space?"),
        "encouragement",
    )
    profile["communication_preference"] = clean_profile_value(
        ask_typed_input("Should I challenge you directly, guide you gently, or balance both?"),
        "balance both",
    )
    profile["check_in_preference"] = clean_profile_value(
        ask_typed_input("Do you want me to check in on your feelings often, sometimes, or only when needed?"),
        "only when needed",
    )

    return profile


def get_candidate_actions(intent: str, policy_action: str) -> list[str]:
    if intent == "safety_risk":
        return ["safety_override"]

    if intent in {"greeting", "small_talk", "acknowledgement", "farewell", "creative_request"}:
        return ["social_reply"]

    if intent == "information_support":
        return ["retrieve", "clarify"]

    if intent == "clarification_needed":
        return ["clarify"]

    if intent == "emotional_expression":
        return ["validate", "clarify", "ground"]

    if intent == "seeking_comfort":
        return ["validate", "ground"]

    if intent == "seeking_guidance":
        return ["validate", "clarify", "plan"]

    if intent == "relationship_support":
        return ["validate", "clarify", "plan"]

    if intent == "goal_support":
        return ["encourage", "clarify", "plan"]

    if intent == "self_regulation":
        return ["validate", "ground", "plan"]

    if intent == "physical_support":
        return ["validate", "plan"]

    if intent == "general_support":
        return ["encourage", "clarify", "validate"]

    return [policy_action]


def get_primary_track(video_out):
    if video_out is None or getattr(video_out, "primary_face_id", None) is None:
        return None

    for track in getattr(video_out, "face_tracks", []):
        if track.track_id == video_out.primary_face_id:
            return track
    return None


def extract_face_crop_from_frame(frame: np.ndarray, bbox):
    if frame is None or bbox is None:
        return None

    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return None

    frame_h, frame_w = frame.shape[:2]

    pad_x = int(0.12 * w)
    pad_y = int(0.12 * h)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_w, x + w + pad_x)
    y2 = min(frame_h, y + h + pad_y)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None

    return crop.copy()


def extract_primary_face_crop(live_frame, live_video_out):
    if live_frame is None or live_video_out is None:
        return None

    primary_bbox = getattr(live_video_out, "primary_bbox", None)
    if primary_bbox is None:
        return None

    return extract_face_crop_from_frame(live_frame, primary_bbox)


def enroll_user_face_samples(
    stream,
    video_model,
    identity_manager: FaceIdentityManager,
    user_id: str,
    target_samples: int = 10,
    max_attempts: int = 40,
    delay_sec: float = 0.18,
) -> int:
    saved = 0
    attempts = 0

    while saved < target_samples and attempts < max_attempts:
        attempts += 1

        frame, _ = stream.get_latest_frame()
        if frame is None:
            time.sleep(delay_sec)
            continue

        video_out = video_model.predict(frame)
        crop = extract_primary_face_crop(frame, video_out)
        primary_track = get_primary_track(video_out)

        if crop is None or primary_track is None:
            time.sleep(delay_sec)
            continue

        if primary_track.quality < 0.35:
            time.sleep(delay_sec)
            continue

        ok = identity_manager.enroll_user_from_crop(user_id, crop)
        if ok:
            saved += 1
            print(f"[AEMI] Face enrollment sample saved: {saved}/{target_samples}")

        time.sleep(delay_sec)

    return saved


def bind_restored_user_to_live_track(ctx: DialogueContext, video_model, video_out) -> None:
    if video_out is None:
        return
    if ctx.session_user_id is None or ctx.session_user_name is None:
        return
    if getattr(video_out, "primary_face_id", None) is None:
        return

    primary_track = get_primary_track(video_out)
    if primary_track is None:
        return

    if primary_track.user_name == ctx.session_user_name:
        return

    video_model.bind_identity_to_track(
        track_id=video_out.primary_face_id,
        user_id=ctx.session_user_id,
        user_name=ctx.session_user_name,
        identity_confidence=getattr(ctx, "identity_confidence", 1.0),
    )


def load_last_user_id() -> str | None:
    if LAST_USER_FILE.exists():
        try:
            user_id = LAST_USER_FILE.read_text(encoding="utf-8").strip()
            return user_id or None
        except Exception:
            return None
    return None


def save_last_user_id(user_id: str) -> None:
    LAST_USER_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAST_USER_FILE.write_text(user_id, encoding="utf-8")


def restore_known_user(conn, ctx: DialogueContext) -> bool:
    """
    Do not blindly restore the last user.
    Returning-user restore is handled by live face recognition.
    """
    return False


def apply_psychology_to_brain(brain, psych: dict) -> None:
    if not psych:
        return

    avg_arousal = float(psych.get("avg_arousal", 0.0))
    avg_valence = float(psych.get("avg_valence", 0.0))
    dominant_intent = str(psych.get("dominant_intent", "")).strip().lower()

    if avg_arousal > 0.70 and "calm" not in brain.tone:
        brain.tone = "calm, warm, grounding"

    if avg_valence < -0.40 and brain.user_need not in {"information_support", "task_execution"}:
        brain.style = "soft and supportive"

    if dominant_intent == "information_support" and "fact" not in brain.style:
        brain.style = "clear_fact_first"

    if dominant_intent == "seeking_guidance" and brain.user_need in {
        "supportive_understanding",
        "general_support",
    }:
        brain.user_need = "practical_guidance"


def is_meaningful_text(text: str) -> bool:
    t = " ".join((text or "").strip().split())
    if not t:
        return False

    lower = t.lower()
    words = lower.split()

    allowed_single_words = {
        "exit", "quit", "hi", "hello", "hey", "bye",
        "thanks", "thank", "yes", "no", "okay", "ok"
    }
    weak_words = {
        "hmm", "hmmm", "mm", "mmm", "uh", "umm", "ah", "oh",
        "quacky", "blah", "huh", "bam", "boom"
    }

    if len(words) == 1:
        w = words[0]

        if w in allowed_single_words:
            return True

        if w in weak_words:
            return False

        if len(w) < 4:
            return False

        if len(set(w)) <= 2:
            return False

        return False

    letters_only = "".join(ch for ch in lower if ch.isalpha())
    if letters_only and len(set(letters_only)) <= 2 and len(letters_only) >= 8:
        return False

    return True

def should_ignore_transcription(text: str) -> bool:
    t = " ".join((text or "").strip().split())
    if not t:
        return True
    if not is_meaningful_text(t):
        return True
    return False


def is_vague_conversational_query(text: str) -> bool:
    t = " ".join((text or "").strip().lower().split())
    vague = {
        "what's happening",
        "whats happening",
        "what is happening",
        "what's going on",
        "whats going on",
        "do you know",
        "for you",
    }
    return t in vague


def main() -> None:
    print("\n[AEMI] Initializing system...\n")

    fallback_user_id = "default_user"
    should_exit = False
    frame_counter = 0
    restored_user = False

    text_model = TextEmotionModel()
    voice_model = VoiceEmotionModel()
    video_model = VideoEmotionModel()
    stt = STTManager(sample_rate=16000, language="en", no_speech_threshold=0.45)
    hf = HuggingFaceResponder(
        request_timeout=8.0,
        max_retries=0,
        ollama_model="llama3.2",
        enable_ollama=True,
    )
    wiki = WikipediaManager()

    conn = init_db()
    memory_manager = MemoryManager(conn)
    adaptive_memory = AdaptiveMemory()
    identity_manager = FaceIdentityManager(conn, match_threshold=0.92)

    learner = ContextualActionLearner(epsilon=0.10)
    ppo = PPOPolicyWrapper()
    ctx = DialogueContext()

    restored_user = restore_known_user(conn, ctx)

    stream = ContinuousStreamManager(
        sample_rate=16000,
        channels=1,
        audio_buffer_sec=10,
        camera_index=0,
        audio_chunk_ms=40,
        max_audio_queue_chunks=512,
        show_camera_window=False,
    )
    stream.start()
    stream.wait_until_ready()

    startup_ignore_until = time.monotonic() + 2.0
    first_real_utterance_seen = False

    vad = VoiceActivityDetector(sample_rate=16000)

    prev_belief = None
    prev_valence = None
    prev_arousal = None
    prev_trend = None

    last_state_key = None
    last_action = None
    cached_video_out = None

    identity_phase = "recognize"   # recognize | onboard | active
    recognition_candidate_user_id = None
    recognition_candidate_hits = 0
    recognition_min_hits = 4
    recognition_fail_cycles = 0
    recognition_fail_limit = 12
    recognition_cooldown_until = 0.0

    print("[AEMI] Ready. Start speaking...\n")

    try:
        while stream.running:
            live_video_out = cached_video_out
            live_frame, _ = stream.get_latest_frame()

            if live_frame is not None:
                frame_counter += 1
                if frame_counter % 3 == 0:
                    live_video_out = video_model.predict(live_frame)
                    cached_video_out = live_video_out
                    bind_restored_user_to_live_track(ctx, video_model, live_video_out)

                if getattr(live_video_out, "annotated_frame", None) is not None:
                    cv2.imshow("AEMI Emotion View", live_video_out.annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        print("\n[AEMI] ESC pressed. Exiting.")
                        should_exit = True

            if should_exit:
                break

            current_time = time.monotonic()

            if (
                ctx.session_user_id is None
                and live_frame is not None
                and live_video_out is not None
                and getattr(live_video_out, "primary_face_id", None) is not None
                and current_time >= recognition_cooldown_until
            ):
                primary_track = get_primary_track(live_video_out)
                face_crop = extract_primary_face_crop(live_frame, live_video_out)

                stable_face_ready = (
                    primary_track is not None
                    and face_crop is not None
                    and primary_track.frames_seen >= 8
                    and primary_track.quality >= 0.35
                    and primary_track.missed_frames == 0
                )

                if stable_face_ready:
                    if identity_phase == "recognize":
                        match = identity_manager.match_face(face_crop)
                        print(
                            f"[AEMI] Face match -> matched={match.matched}, "
                            f"user_id={match.user_id}, score={match.score:.3f}, reason={match.reason}"
                        )

                        if match.matched and match.user_id:
                            if recognition_candidate_user_id == match.user_id:
                                recognition_candidate_hits += 1
                            else:
                                recognition_candidate_user_id = match.user_id
                                recognition_candidate_hits = 1

                            recognition_fail_cycles = 0

                            if recognition_candidate_hits >= recognition_min_hits:
                                profile = load_user_profile(conn, match.user_id)
                                if profile:
                                    user_name = profile.get("name", "User")

                                    bind_session_user(
                                        ctx,
                                        user_id=match.user_id,
                                        user_name=user_name,
                                        identity_confidence=float(match.score),
                                        face_track_id=getattr(live_video_out, "primary_face_id", None),
                                    )

                                    ctx.slots.update(profile)

                                    if getattr(live_video_out, "primary_face_id", None) is not None:
                                        video_model.bind_identity_to_track(
                                            track_id=live_video_out.primary_face_id,
                                            user_id=match.user_id,
                                            user_name=user_name,
                                            identity_confidence=float(match.score),
                                        )

                                    print(
                                        f"\nAEMI: Welcome back, {user_name}. "
                                        f"I recognized you and restored your profile."
                                    )

                                    restored_user = True
                                    identity_phase = "active"
                                    recognition_candidate_user_id = None
                                    recognition_candidate_hits = 0
                                    recognition_fail_cycles = 0
                                    recognition_cooldown_until = time.monotonic() + 2.0
                                    time.sleep(0.2)
                                    continue

                        else:
                            recognition_candidate_user_id = None
                            recognition_candidate_hits = 0
                            recognition_fail_cycles += 1

                            if recognition_fail_cycles >= recognition_fail_limit:
                                identity_phase = "onboard"
                                print("[AEMI] No known user matched. Switching to new-user onboarding.")

                    elif identity_phase == "onboard" and not getattr(ctx, "name_prompt_done", False):
                        ctx.name_prompt_done = True

                        typed_name = ask_typed_input("I can see a new user. Please type your name once.")
                        while not typed_name:
                            typed_name = ask_typed_input("Name cannot be empty. Please type your name.")

                        confirmed_name = typed_name.strip().title()
                        new_user_id = f"user_{uuid4().hex[:10]}"

                        bind_session_user(
                            ctx,
                            user_id=new_user_id,
                            user_name=confirmed_name,
                            identity_confidence=1.0,
                            face_track_id=getattr(live_video_out, "primary_face_id", None),
                        )

                        if getattr(live_video_out, "primary_face_id", None) is not None:
                            video_model.bind_identity_to_track(
                                track_id=live_video_out.primary_face_id,
                                user_id=new_user_id,
                                user_name=confirmed_name,
                                identity_confidence=1.0,
                            )

                        profile = collect_user_profile()
                        profile["name"] = confirmed_name

                        ctx.slots.update(profile)
                        save_user_profile(conn, new_user_id, profile)
                        save_last_user_id(new_user_id)

                        saved_face_templates = enroll_user_face_samples(
                            stream=stream,
                            video_model=video_model,
                            identity_manager=identity_manager,
                            user_id=new_user_id,
                            target_samples=10,
                            max_attempts=40,
                            delay_sec=0.18,
                        )

                        print(f"[AEMI] Saved {saved_face_templates} face template(s) for {confirmed_name}.")

                        welcome_text = (
                            f"Nice to meet you, {confirmed_name}. "
                            "I understand you a bit better now, and I’m ready whenever you are."
                        )
                        print(f"\nAEMI: {welcome_text}")
                        append_trace("[typed_onboarding]", welcome_text)

                        log_interaction(conn, {
                            "user_id": new_user_id,
                            "text": "[typed onboarding completed]",
                            "emotions": {},
                            "valence": 0.0,
                            "arousal": 0.0,
                            "trend": 0.0,
                            "intent": "identity_onboarding",
                            "readiness": 1.0,
                            "action": "bind_new_user",
                            "response": welcome_text,
                        })

                        restored_user = True
                        identity_phase = "active"
                        recognition_candidate_user_id = None
                        recognition_candidate_hits = 0
                        recognition_fail_cycles = 0
                        recognition_cooldown_until = time.monotonic() + 2.0
                        time.sleep(0.2)

            if should_exit:
                break

            chunk = stream.read_audio_chunk(timeout=0.05)
            if chunk is None:
                continue

            if time.monotonic() < startup_ignore_until:
                continue

            vad_res = vad.update(
                chunk.data,
                chunk.start_frame,
                chunk.end_frame,
                chunk.start_time,
                chunk.end_time,
            )

            if vad_res.state == "speech_start":
                print(
                    "\n[AEMI] Speech started "
                    f"(energy={vad_res.energy:.5f}, "
                    f"threshold={vad_res.threshold:.5f}, "
                    f"noise_floor={vad_res.noise_floor:.5f}, "
                    f"speech_prob={getattr(vad_res, 'speech_prob', 0.0):.3f})"
                )
                continue

            if vad_res.state in {"silence", "speech_active", "speech_tail", "speech_tail_keepalive"}:
                continue

            if vad_res.state == "discarded_short_burst":
                print(
                    "\n[AEMI] Short audio burst discarded "
                    f"(energy={vad_res.energy:.5f}, threshold={vad_res.threshold:.5f})"
                )
                continue

            if vad_res.state == "speech_max_duration_flush":
                print("\n[AEMI] Max utterance duration reached; flushing segment.")

            segment = vad_res.segment
            if segment is None:
                continue

            if not first_real_utterance_seen and segment.total_duration < 1.5:
                print(f"\n[AEMI] Ignored startup utterance {segment.utterance_id}.")
                continue

            if first_real_utterance_seen and segment.total_duration < 1.0:
                print(f"\n[AEMI] Ignored too-short utterance {segment.utterance_id}.")
                continue

            capture = stream.build_utterance_capture(
                segment.utterance_id,
                segment.audio,
                segment.start_frame,
                segment.end_frame,
                segment.start_time,
                segment.end_time,
            )

            audio = normalize_audio(segment.audio)
            transcription = stt.transcribe_segment(audio, segment.utterance_id)

            if transcription.suppressed_duplicate:
                print(f"\n[AEMI] Duplicate utterance {segment.utterance_id} suppressed.")
                continue

            if getattr(transcription, "skipped", False):
                print(
                    f"\n[AEMI] STT skipped: {transcription.skip_reason} | "
                    f"audio_dur={transcription.audio_duration_sec} | "
                    f"avg_amp={transcription.avg_abs_amplitude}"
                )
                continue

            text = transcription.text.strip()
            if not text:
                print(
                    f"\n[AEMI] Utterance {segment.utterance_id} returned empty transcription | "
                    f"audio_dur={getattr(transcription, 'audio_duration_sec', 'n/a')} | "
                    f"avg_amp={getattr(transcription, 'avg_abs_amplitude', 'n/a')}"
                )
                continue

            if should_ignore_transcription(text) or looks_like_noisy_stt(text):
                print(
                    f"\n[AEMI] Ignored low-meaning transcription: '{text}' | "
                    f"audio_dur={getattr(transcription, 'audio_duration_sec', 'n/a')} | "
                    f"avg_amp={getattr(transcription, 'avg_abs_amplitude', 'n/a')}"
                )
                continue

            first_real_utterance_seen = True
            print(f"\nUser: {text}")

            if text.lower().strip() in {"exit", "quit"}:
                print("\n[AEMI] Exit command received.")
                should_exit = True

                ctx.session_user_id = None
                ctx.session_user_name = None
                ctx.identity_confidence = 0.0
                ctx.pending_question = None
                ctx.active_mode = None

                identity_phase = "recognize"
                recognition_candidate_user_id = None
                recognition_candidate_hits = 0
                recognition_fail_cycles = 0

            if should_exit:
                break

            current_user_id = ctx.session_user_id or fallback_user_id

            safety = detect_crisis(text)
            if safety.risk_level == "high":
                safe_response = (
                    "I’m really sorry you’re feeling this overwhelmed. "
                    "You deserve immediate support right now. Please contact "
                    "emergency services or a crisis helpline now, and tell a "
                    "trusted person near you that you need urgent help."
                )
                print(f"\nAEMI: {safe_response}")
                append_trace(text, safe_response)

                log_interaction(conn, {
                    "user_id": current_user_id,
                    "text": text,
                    "emotions": {},
                    "valence": 0.0,
                    "arousal": 0.0,
                    "trend": 0.0,
                    "intent": "safety_risk",
                    "readiness": 0.0,
                    "action": "safety_override",
                    "response": safe_response,
                })
                continue

            text_out = text_model.predict(text)
            voice_out = voice_model.predict(capture.audio)

            perceptions = [text_out]
            if getattr(voice_out, "quality", 0.0) > 0:
                perceptions.append(voice_out)
            if live_video_out is not None and getattr(live_video_out, "quality", 0.0) > 0:
                perceptions.append(live_video_out)

            fusion = confidence_weighted_fusion(perceptions)
            emotions = fusion.fused_emotions

            print("\nFusion Weights:")
            print(fusion.modality_weights)
            print("Fusion Reliabilities:")
            print(getattr(fusion, "modality_reliabilities", {}))
            print("Fusion Support Mass:", getattr(fusion, "support_mass", 0.0))

            bs = build_belief_state(
                emotion_probs=emotions,
                prev_belief=prev_belief,
                prev_arousal=prev_arousal,
                prev_trend=prev_trend,
                support_mass=getattr(fusion, "support_mass", None),
            )

            if (
                last_state_key is not None
                and last_action is not None
                and prev_valence is not None
                and prev_arousal is not None
            ):
                reward = compute_turn_reward(
                    prev_valence=prev_valence,
                    prev_arousal=prev_arousal,
                    current_valence=bs.valence,
                    current_arousal=bs.arousal,
                    user_replied=True,
                )
                learner.update(last_state_key, last_action, reward)
                print(
                    f"[AEMI] Learner update | state={last_state_key} | "
                    f"action={last_action} | reward={reward:.3f}"
                )

            intent = detect_intent(text, ctx)
            
            # Reset stale creative mode if the user clearly switched topic
            if getattr(ctx, "active_mode", None) == "creative":
                creative_signals = [
                    "story", "king", "queen", "treasure", "adventure", "forest", "magic"
                    "dragon", "castle", "mystery", "legend", "hero", "villain", "myth", "epic"
                    ]
                lowered = text.lower()
                if not any(sig in lowered for sig in creative_signals) and intent.intent != "creative_request":
                    print("[AEMI] Resetting stale creative context")
                    if ctx.pending_question == "creative_followup":
                        ctx.pending_question = None

            ctx.active_mode = None
            ctx.active_thread = None
            
            readiness = compute_readiness(bs.arousal, intent.intent, bs.trend)


            print(
                f"[AEMI] Intent={intent.intent} | Valence={bs.valence:.2f} | "
                f"Arousal={bs.arousal:.2f} | Readiness={readiness.readiness:.2f}"
            )

            policy_decision = decide_action(
                intent.intent,
                readiness.readiness,
                bs.arousal,
                bs.trend,
            )

            dstate = build_decision_state(
                intent=intent.intent,
                readiness=readiness.readiness,
                valence=bs.valence,
                arousal=bs.arousal,
                trend=bs.trend,
                active_mode=getattr(ctx, "active_mode", None),
            )
            state_key = dstate.as_key()

            encoded_state = encode_state(
                emotion_probs=emotions,
                valence=bs.valence,
                arousal=bs.arousal,
                trend=bs.trend,
                readiness=readiness.readiness,
                intent=intent.intent,
                active_mode=getattr(ctx, "active_mode", None),
                support_mass=getattr(fusion, "support_mass", 0.0),
                modality_reliabilities=getattr(fusion, "modality_reliabilities", {}),
                last_action=last_action,
            )
            print(f"[AEMI] PPO State dim={encoded_state.dim}")

            candidate_actions = get_candidate_actions(intent.intent, policy_decision.action)

            ppo_result = ppo.predict_action(
                state_vector=encoded_state.vector,
                candidate_actions=candidate_actions,
            )
            print(
                f"[AEMI PPO] action={ppo_result.action} | "
                f"source={ppo_result.source} | "
                f"fallback={ppo_result.fallback_used} | "
                f"conf={ppo_result.confidence:.2f}"
            )

            print(f"[AEMI] Decision state: {state_key}")
            print(f"[AEMI] Candidate actions: {candidate_actions}")

            if not ppo_result.fallback_used:
                chosen_action = ppo_result.action
                print("[AEMI] Using PPO decision")
            else:
                chosen_action = learner.choose(state_key, candidate_actions)
                print("[AEMI] Using learner fallback")

            print(f"[AEMI] Final chosen action: {chosen_action}")
            print(f"[AEMI] Learned stats: {learner.get_state_stats(state_key)}")

            plan = build_interaction_plan(
                intent.intent,
                readiness.readiness,
                bs.valence,
                bs.arousal,
                bs.trend,
                ctx,
            )

            psych = get_user_psychology(conn, current_user_id)

            brain = make_brain_decision(
                text,
                intent.intent,
                readiness.readiness,
                bs.valence,
                bs.arousal,
                bs.trend,
                plan,
                ctx,
                "low",
                adaptive_memory.summarize_for_brain(current_user_id),
                psych=psych,
            )

            apply_psychology_to_brain(brain, psych)

            if intent.intent == "information_support" and looks_like_ambiguous_info_query(text):
                chosen_action = "clarify"
                brain.recommended_action = "clarify"

            if brain.user_need in {"emotional_support", "stabilize_then_guide", "gentle_recovery_support"}:
                chosen_action = brain.recommended_action
            elif intent.intent in {"relationship_support", "seeking_comfort", "clarification_needed"}:
                chosen_action = brain.recommended_action
            else:
                brain.recommended_action = chosen_action
                
            if intent.intent == "seeking_guidance" and chosen_action == "clarify":
                lowered = text.lower()
                if any(k in lowered for k in ["help me", "prepare", "interview", "communication", "questions"]):
                    chosen_action = "plan"
                    brain.recommended_action = "plan"

            retrieval = build_retrieval_decision(
                text,
                intent.intent,
                brain.user_need,
                readiness.readiness,
                brain.execution_target,
            )

            web = build_web_search_decision(
                text,
                intent.intent,
                readiness.readiness,
                brain,
            )

            if is_vague_conversational_query(text):
                if hasattr(web, "should_search"):
                    web.should_search = False
                if hasattr(retrieval, "should_retrieve"):
                    retrieval.should_retrieve = False

            wiki_context = "Wikipedia grounding: None"
            if getattr(web, "should_search", False) and getattr(web, "query", None):
                result = wiki.retrieve_grounding(web.query)
                if result.found:
                    wiki_context = (
                        f"Wikipedia title: {result.title}\n"
                        f"Wikipedia summary: {result.summary}\n"
                        f"Source: {result.source_url}"
                    )

            resp = generate_response(chosen_action, text, intent.intent, ctx)

            response_context = build_response_context(
                intent.intent,
                readiness.readiness,
                bs.valence,
                bs.arousal,
                bs.trend,
                plan,
                ctx,
            )

            memory_context = memory_manager.build_memory_prompt_context(current_user_id, text)

            llm_user_text = text
            if ctx.session_user_name:
                llm_user_text = (
                    f"You are talking to {ctx.session_user_name}.\n"
                    f"Always follow these preferences strictly:\n"
                    f"- Support mode: {ctx.slots.get('primary_support_mode', '')}\n"
                    f"- Style: {ctx.slots.get('response_style', '')}\n"
                    f"- Tone: {ctx.slots.get('tone_preference', '')}\n"
                    f"- Decision style: {ctx.slots.get('decision_style', '')}\n"
                    f"- Motivation: {ctx.slots.get('motivation_style', '')}\n"
                    f"- Communication: {ctx.slots.get('communication_preference', '')}\n"
                    f"- Check-in preference: {ctx.slots.get('check_in_preference', '')}\n"
                    f"\nAdapt all responses to match this user.\n\n"
                    f"User message: {text}"
                )

            fast_social_texts = {
                "hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "bye"
            }

            if text.lower().strip() in fast_social_texts and intent.intent in {
                "greeting", "acknowledgement", "farewell", "small_talk"
            }:
                final = resp.text if resp is not None else "I'm here."
            else:
                final = hf.generate(
                    user_text=llm_user_text,
                    brain=brain,
                    plan=plan,
                    response_context=response_context,
                    retrieval_decision=retrieval,
                    memory_context=memory_context,
                    wikipedia_context=wiki_context,
                    followup_question=resp.followup_question if resp else None,
                )

            if hf.last_stats is not None:
                print(
                    f"[AEMI] LLM latency={hf.last_stats.latency_ms:.1f} ms | "
                    f"fallback={hf.last_stats.used_fallback} | "
                    f"chars={hf.last_stats.response_chars}"
                )

            print(f"\nAEMI: {final}")

            if resp is not None:
                update_context_after_response(ctx, resp.followup_question)
            else:
                ctx.pending_question = None

            log_interaction(conn, {
                "user_id": current_user_id,
                "text": text,
                "emotions": emotions,
                "valence": bs.valence,
                "arousal": bs.arousal,
                "trend": bs.trend,
                "intent": intent.intent,
                "readiness": readiness.readiness,
                "action": chosen_action,
                "response": final,
            })

            save_behavior_memory(
                conn,
                current_user_id,
                bs.valence,
                bs.arousal,
                intent.intent,
            )

            append_trace(text, final)

            adaptive_memory.update_after_turn(
                current_user_id,
                bs.valence,
                bs.arousal,
                intent.intent,
                chosen_action,
                brain.tone,
                brain.style,
                None,
            )

            prev_belief = bs.b
            prev_valence = bs.valence
            prev_arousal = bs.arousal
            prev_trend = bs.trend

            last_state_key = state_key
            last_action = chosen_action

    finally:
        print("\n[AEMI] Shutting down...")

        try:
            stream.running = False
        except Exception:
            pass

        try:
            stream.stop()
        except Exception as exc:
            print(f"[AEMI] Stream stop error: {exc}")

        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception as exc:
            print(f"[AEMI] OpenCV shutdown error: {exc}")

        try:
            trailing_segment = vad.flush()
            if trailing_segment is not None:
                print(f"\n[AEMI] Flushed trailing utterance {trailing_segment.utterance_id} on shutdown.")
        except Exception as exc:
            print(f"\n[AEMI] VAD flush error during shutdown: {exc}")


if __name__ == "__main__":
    main()
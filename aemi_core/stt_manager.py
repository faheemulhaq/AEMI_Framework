from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional
import hashlib
import time
import re

import numpy as np

try:
    import whisper
except ImportError:
    class _MissingWhisper:
        def load_model(self, *args, **kwargs):
            raise ImportError("openai-whisper is required for speech transcription.")

    whisper = _MissingWhisper()


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: Optional[str]
    segment_id: Optional[int]
    suppressed_duplicate: bool = False
    skipped: bool = False
    skip_reason: Optional[str] = None
    latency_ms: Optional[float] = None
    audio_duration_sec: Optional[float] = None
    avg_abs_amplitude: Optional[float] = None


class STTManager:
    """
    More conservative turn-level STT manager for finalized utterances.

    Improvements:
    - stronger quality gating
    - duplicate suppression
    - bad-text filtering after Whisper
    - repeated/nonsense transcription rejection
    - better observability
    """

    def __init__(
        self,
        model_name: str = "base",
        sample_rate: int = 16000,
        language: Optional[str] = "en",
        no_speech_threshold: float = 0.60,
        duplicate_cache_size: int = 128,
        min_audio_sec: float = 0.45,
        max_audio_sec: float = 20.0,
        min_avg_abs_amplitude: float = 0.006,
        fingerprint_bytes: int = 4000,
        compression_ratio_threshold: float = 2.2,
        logprob_threshold: float = -1.0,
    ):
        self.sample_rate = int(sample_rate)
        self.language = language
        self.no_speech_threshold = float(no_speech_threshold)
        self.min_audio_sec = float(min_audio_sec)
        self.max_audio_sec = float(max_audio_sec)
        self.min_avg_abs_amplitude = float(min_avg_abs_amplitude)
        self.fingerprint_bytes = int(fingerprint_bytes)
        self.compression_ratio_threshold = float(compression_ratio_threshold)
        self.logprob_threshold = float(logprob_threshold)

        self._recent_segment_ids: deque[int] = deque(maxlen=duplicate_cache_size)
        self._recent_segment_id_set: set[int] = set()

        self._recent_audio_fingerprints: deque[str] = deque(maxlen=duplicate_cache_size)
        self._recent_audio_fingerprint_set: set[str] = set()

        try:
            self.model = whisper.load_model(model_name)
            self.available = True
            print("[STTManager] Whisper loaded successfully")
        except Exception as exc:
            print(f"[STTManager] Whisper failed: {exc}")
            self.available = False
            self.model = None

    def transcribe(self, audio: np.ndarray, segment_id: Optional[int] = None) -> str:
        return self.transcribe_segment(audio, segment_id=segment_id).text

    def transcribe_segment(
        self,
        audio: np.ndarray,
        segment_id: Optional[int] = None,
    ) -> TranscriptionResult:
        if not self.available or audio is None:
            return TranscriptionResult(
                text="",
                language=self.language,
                segment_id=segment_id,
                skipped=True,
                skip_reason="stt_unavailable_or_audio_none",
            )

        prepared = self._prepare_audio(audio)
        if prepared is None:
            return TranscriptionResult(
                text="",
                language=self.language,
                segment_id=segment_id,
                skipped=True,
                skip_reason="invalid_or_empty_audio",
            )

        audio_duration_sec = len(prepared) / float(self.sample_rate)
        avg_abs_amplitude = float(np.mean(np.abs(prepared))) if prepared.size > 0 else 0.0

        # duplicate segment id
        if segment_id is not None and segment_id in self._recent_segment_id_set:
            return TranscriptionResult(
                text="",
                language=self.language,
                segment_id=segment_id,
                suppressed_duplicate=True,
                skipped=True,
                skip_reason="duplicate_segment_id",
                audio_duration_sec=audio_duration_sec,
                avg_abs_amplitude=avg_abs_amplitude,
            )

        # stronger audio gates
        if audio_duration_sec < self.min_audio_sec:
            return TranscriptionResult(
                text="",
                language=self.language,
                segment_id=segment_id,
                skipped=True,
                skip_reason="audio_too_short",
                audio_duration_sec=audio_duration_sec,
                avg_abs_amplitude=avg_abs_amplitude,
            )

        if audio_duration_sec > self.max_audio_sec:
            prepared = prepared[: int(self.max_audio_sec * self.sample_rate)]
            audio_duration_sec = len(prepared) / float(self.sample_rate)

        if avg_abs_amplitude < self.min_avg_abs_amplitude:
            return TranscriptionResult(
                text="",
                language=self.language,
                segment_id=segment_id,
                skipped=True,
                skip_reason="audio_too_quiet",
                audio_duration_sec=audio_duration_sec,
                avg_abs_amplitude=avg_abs_amplitude,
            )

        # duplicate audio fingerprint
        audio_fp = self._audio_fingerprint(prepared)
        if audio_fp in self._recent_audio_fingerprint_set:
            return TranscriptionResult(
                text="",
                language=self.language,
                segment_id=segment_id,
                suppressed_duplicate=True,
                skipped=True,
                skip_reason="duplicate_audio_fingerprint",
                audio_duration_sec=audio_duration_sec,
                avg_abs_amplitude=avg_abs_amplitude,
            )

        start = time.monotonic()
        try:
            result = self.model.transcribe(
                prepared,
                fp16=False,
                language=self.language,
                condition_on_previous_text=False,
                temperature=0.0,
                no_speech_threshold=self.no_speech_threshold,
                compression_ratio_threshold=self.compression_ratio_threshold,
                logprob_threshold=self.logprob_threshold,
            )
            latency_ms = (time.monotonic() - start) * 1000.0

            raw_text = result.get("text", "")
            text = self._clean_transcription(raw_text)
            language = result.get("language", self.language)

            if self._should_reject_transcription(text, language):
                return TranscriptionResult(
                    text="",
                    language=language,
                    segment_id=segment_id,
                    skipped=True,
                    skip_reason="low_meaning_or_noisy_transcription",
                    latency_ms=latency_ms,
                    audio_duration_sec=audio_duration_sec,
                    avg_abs_amplitude=avg_abs_amplitude,
                )

            if segment_id is not None:
                self._remember_segment(segment_id)
            self._remember_audio_fingerprint(audio_fp)

            return TranscriptionResult(
                text=text,
                language=language,
                segment_id=segment_id,
                latency_ms=latency_ms,
                audio_duration_sec=audio_duration_sec,
                avg_abs_amplitude=avg_abs_amplitude,
            )

        except Exception as exc:
            print(f"[STT ERROR]: {exc}")
            return TranscriptionResult(
                text="",
                language=self.language,
                segment_id=segment_id,
                skipped=True,
                skip_reason="whisper_exception",
                audio_duration_sec=audio_duration_sec,
                avg_abs_amplitude=avg_abs_amplitude,
            )

    def _prepare_audio(self, audio: np.ndarray) -> Optional[np.ndarray]:
        arr = np.asarray(audio, dtype=np.float32)

        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)

        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        if arr.size == 0:
            return None

        arr = np.copy(arr)

        peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if peak > 1.0:
            arr = arr / peak

        # light normalization, but keep natural signal shape
        rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size > 0 else 0.0
        if 0.0 < rms < 0.03:
            gain = min(3.0, 0.03 / max(rms, 1e-6))
            arr = np.clip(arr * gain, -1.0, 1.0)

        return arr.astype(np.float32, copy=False)

    def _clean_transcription(self, text: str) -> str:
        text = str(text or "").strip()

        # collapse whitespace
        text = " ".join(text.split())

        # remove obvious repeated punctuation noise
        text = re.sub(r"[.]{2,}", ".", text)
        text = re.sub(r"[?]{2,}", "?", text)
        text = re.sub(r"[!]{2,}", "!", text)

        return text.strip()

    def _should_reject_transcription(self, text: str, language: Optional[str]) -> bool:
        t = " ".join((text or "").strip().lower().split())
        if not t:
            return True

        words = t.split()

        # single tiny fragment
        if len(words) == 1 and len(words[0]) <= 1:
            return True

        # filler-only outputs
        filler = {
            "hmm", "hmmm", "mm", "mmm", "uh", "uhh", "umm", "ah", "oh", "huh"
        }
        if all(w in filler for w in words):
            return True

        # very short, low-information fragments
        low_meaning_exact = {
            "i", "you", "he", "she", "it", "they",
            "anything", "something", "someone",
            "hmm.", "mm.", "uh.", "oh."
        }
        if t in low_meaning_exact:
            return True

        # too many repeated identical words
        unique_ratio = len(set(words)) / max(1, len(words))
        if len(words) >= 6 and unique_ratio < 0.35:
            return True

        # repeated long phrase like "the one who's the one who's..."
        if len(words) >= 10:
            counts = {}
            for w in words:
                counts[w] = counts.get(w, 0) + 1
            if max(counts.values()) >= max(5, len(words) // 2):
                return True

        # reject very long single-token script garbage
        if len(words) == 1 and len(words[0]) > 30:
            return True

        # if forcing English and transcription looks non-English/noisy, reject
        if self.language == "en" and language not in {None, "en"}:
            # allow only if text is still clearly short English-like
            ascii_letters = sum(ch.isascii() and ch.isalpha() for ch in t)
            total_letters = sum(ch.isalpha() for ch in t)
            if total_letters > 0 and ascii_letters / total_letters < 0.75:
                return True

        return False

    def _audio_fingerprint(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return "empty"

        clipped = np.clip(audio, -1.0, 1.0)
        max_samples = max(1, self.fingerprint_bytes // 2)
        prefix = clipped[:max_samples]
        quantized = (prefix * 32767.0).astype(np.int16, copy=False)
        return hashlib.sha1(quantized.tobytes()).hexdigest()

    def _remember_segment(self, segment_id: int) -> None:
        if segment_id in self._recent_segment_id_set:
            return

        if len(self._recent_segment_ids) == self._recent_segment_ids.maxlen:
            expired = self._recent_segment_ids.popleft()
            self._recent_segment_id_set.discard(expired)

        self._recent_segment_ids.append(segment_id)
        self._recent_segment_id_set.add(segment_id)

    def _remember_audio_fingerprint(self, audio_fp: str) -> None:
        if audio_fp in self._recent_audio_fingerprint_set:
            return

        if len(self._recent_audio_fingerprints) == self._recent_audio_fingerprints.maxlen:
            expired = self._recent_audio_fingerprints.popleft()
            self._recent_audio_fingerprint_set.discard(expired)

        self._recent_audio_fingerprints.append(audio_fp)
        self._recent_audio_fingerprint_set.add(audio_fp)

    def get_runtime_stats(self) -> dict:
        return {
            "available": self.available,
            "sample_rate": self.sample_rate,
            "language": self.language,
            "cached_segment_ids": len(self._recent_segment_ids),
            "cached_audio_fingerprints": len(self._recent_audio_fingerprints),
            "no_speech_threshold": self.no_speech_threshold,
            "min_audio_sec": self.min_audio_sec,
            "max_audio_sec": self.max_audio_sec,
            "min_avg_abs_amplitude": self.min_avg_abs_amplitude,
            "compression_ratio_threshold": self.compression_ratio_threshold,
            "logprob_threshold": self.logprob_threshold,
        }
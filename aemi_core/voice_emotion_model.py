from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from aemi_core.text_emotion_model import PerceptionOutput


@dataclass(frozen=True)
class VoiceFeatures:
    duration_sec: float
    sample_rate: int

    # Raw amplitude-domain features
    rms_energy: float
    avg_abs_amplitude: float
    peak_amplitude: float

    # Shape / voicing proxies
    zcr: float
    dynamic_range: float
    silence_ratio: float

    # Light normalization-derived helper
    normalized_rms_energy: float


class VoiceEmotionModel:
    """
    Utterance-level voice emotion model for AEMI.

    Runtime assumptions:
    - main.py or the stream runtime supplies finalized utterance audio
    - this module should not be the primary microphone owner in production
    - it returns a PerceptionOutput for multimodal fusion

    Current implementation:
    - lightweight acoustic heuristics
    - stronger quality/confidence estimation than simple peak-normalized energy
    - preserves raw amplitude information for affect intensity
    """

    def __init__(
        self,
        default_duration: float = 3.0,
        default_sample_rate: int = 16000,
        silence_amp_threshold: float = 0.008,
    ):
        self.default_duration = float(default_duration)
        self.default_sample_rate = int(default_sample_rate)
        self.silence_amp_threshold = float(silence_amp_threshold)
        self.available = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_live_audio(
        self,
        duration_sec: Optional[float] = None,
        sample_rate: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """
        Kept only as a compatibility fallback.
        In the real runtime, audio should come from ContinuousStreamManager.
        """
        duration_sec = duration_sec or self.default_duration
        sample_rate = sample_rate or self.default_sample_rate
        return self._record_from_mic(duration_sec=duration_sec, sample_rate=sample_rate)

    def predict(
        self,
        audio_input: Optional[np.ndarray] = None,
        duration_sec: Optional[float] = None,
        sample_rate: Optional[int] = None,
    ) -> PerceptionOutput:
        duration_sec = duration_sec or self.default_duration
        sample_rate = sample_rate or self.default_sample_rate

        try:
            if audio_input is None:
                audio = self._record_from_mic(duration_sec=duration_sec, sample_rate=sample_rate)
            else:
                audio = np.asarray(audio_input, dtype=np.float32)

            if audio is None or len(audio) == 0:
                return self._empty_output()

            features = self._extract_features(audio, sample_rate=sample_rate)
            quality = self._estimate_quality(features)

            if quality <= 0.05:
                return self._empty_output()

            emotion_probs = self._infer_emotions(features)
            confidence = self._estimate_confidence(features, quality)

            return PerceptionOutput(
                emotion_probs=emotion_probs,
                confidence=confidence,
                quality=quality,
                source="voice"
            )

        except Exception as e:
            print(f"[VoiceEmotionModel] fallback due to error: {e}")
            return self._empty_output()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _record_from_mic(self, duration_sec: float, sample_rate: int) -> Optional[np.ndarray]:
        """
        Compatibility fallback only.
        Production runtime should supply utterance audio externally.
        """
        try:
            import sounddevice as sd
        except ImportError:
            self.available = False
            print("[VoiceEmotionModel] sounddevice is not installed.")
            return None

        try:
            frames = int(duration_sec * sample_rate)
            print(f"[VoiceEmotionModel] Recording live audio for {duration_sec:.1f}s...")

            recording = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=1,
                dtype="float32"
            )
            sd.wait()

            return recording.flatten()

        except Exception as e:
            self.available = False
            print(f"[VoiceEmotionModel] microphone capture failed: {e}")
            return None

    def _prepare_audio(self, audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        return audio.astype(np.float32, copy=False)

    def _extract_features(self, audio: np.ndarray, sample_rate: int) -> VoiceFeatures:
        audio = self._prepare_audio(audio)

        if len(audio) == 0 or sample_rate <= 0:
            return VoiceFeatures(
                duration_sec=0.0,
                sample_rate=sample_rate,
                rms_energy=0.0,
                avg_abs_amplitude=0.0,
                peak_amplitude=0.0,
                zcr=0.0,
                dynamic_range=0.0,
                silence_ratio=1.0,
                normalized_rms_energy=0.0,
            )

        duration_sec = len(audio) / float(sample_rate)

        # Raw amplitude-domain features
        rms_energy = float(np.sqrt(np.mean(np.square(audio))))
        avg_abs_amplitude = float(np.mean(np.abs(audio)))
        peak_amplitude = float(np.max(np.abs(audio)))

        # Zero-crossing rate
        if len(audio) > 1:
            signs = np.sign(audio)
            signs[signs == 0] = 1
            zcr = float(np.mean(signs[:-1] != signs[1:]))
        else:
            zcr = 0.0

        # Dynamic range proxy
        p95 = float(np.percentile(np.abs(audio), 95))
        p20 = float(np.percentile(np.abs(audio), 20))
        dynamic_range = max(0.0, p95 - p20)

        # Silence ratio proxy
        silence_ratio = float(np.mean(np.abs(audio) < self.silence_amp_threshold))

        # Helper normalized feature for stability only, not primary intensity
        if peak_amplitude > 1e-8:
            normalized_audio = audio / peak_amplitude
            normalized_rms_energy = float(np.sqrt(np.mean(np.square(normalized_audio))))
        else:
            normalized_rms_energy = 0.0

        return VoiceFeatures(
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            rms_energy=rms_energy,
            avg_abs_amplitude=avg_abs_amplitude,
            peak_amplitude=peak_amplitude,
            zcr=zcr,
            dynamic_range=dynamic_range,
            silence_ratio=silence_ratio,
            normalized_rms_energy=normalized_rms_energy,
        )

    def _estimate_quality(self, features: VoiceFeatures) -> float:
        # Duration: utterances under ~0.35s are usually weak for voice affect
        duration_score = float(np.clip(features.duration_sec / 2.0, 0.0, 1.0))

        # Raw energy: too quiet means weak signal
        energy_score = float(np.clip(features.rms_energy / 0.05, 0.0, 1.0))

        # Silence ratio: too much silence lowers usefulness
        silence_score = float(np.clip(1.0 - features.silence_ratio, 0.0, 1.0))

        # ZCR sanity: extremely low or extremely high often means poor voice signal
        if features.zcr < 0.003:
            zcr_score = 0.15
        elif features.zcr > 0.35:
            zcr_score = 0.25
        else:
            zcr_score = 1.0

        # Dynamic variation helps emotional inference
        dynamics_score = float(np.clip(features.dynamic_range / 0.08, 0.0, 1.0))

        quality = (
            0.28 * duration_score
            + 0.26 * energy_score
            + 0.18 * silence_score
            + 0.12 * zcr_score
            + 0.16 * dynamics_score
        )
        return float(np.clip(quality, 0.0, 1.0))

    def _estimate_confidence(self, features: VoiceFeatures, quality: float) -> float:
        intensity_score = float(np.clip(features.avg_abs_amplitude / 0.06, 0.0, 1.0))
        stability_score = float(np.clip(features.normalized_rms_energy / 0.35, 0.0, 1.0))
        voiced_score = float(np.clip(1.0 - features.silence_ratio, 0.0, 1.0))

        confidence = (
            0.45 * quality
            + 0.20 * intensity_score
            + 0.20 * stability_score
            + 0.15 * voiced_score
        )
        return float(np.clip(confidence, 0.0, 1.0))

    def _infer_emotions(self, features: VoiceFeatures) -> dict:
        """
        Heuristic utterance-level acoustic emotion inference.

        Still lightweight, but better structured:
        - raw amplitude contributes to intensity-related affect
        - ZCR contributes to activation/tension
        - silence_ratio and low energy contribute to subdued affect
        """

        energy = features.rms_energy
        avg_amp = features.avg_abs_amplitude
        zcr = features.zcr
        silence_ratio = features.silence_ratio
        dynamic_range = features.dynamic_range

        anger = 0.0
        disgust = 0.0
        fear = 0.0
        joy = 0.0
        neutral = 0.0
        sadness = 0.0
        surprise = 0.0

        high_activation = energy >= 0.06 or avg_amp >= 0.05
        medium_activation = 0.03 <= energy < 0.06
        low_activation = energy < 0.03

        tense_signal = zcr >= 0.10
        very_tense_signal = zcr >= 0.18
        calm_signal = zcr < 0.06

        dynamic_signal = dynamic_range >= 0.06
        low_variation = dynamic_range < 0.025

        if high_activation and tense_signal:
            anger += 0.30
            fear += 0.18
            surprise += 0.12

        if high_activation and calm_signal:
            joy += 0.30
            surprise += 0.10

        if medium_activation and calm_signal:
            neutral += 0.32
            joy += 0.10

        if low_activation and calm_signal:
            sadness += 0.34
            neutral += 0.24

        if low_activation and silence_ratio > 0.40:
            sadness += 0.20
            neutral += 0.10

        if medium_activation and tense_signal:
            fear += 0.24
            surprise += 0.14

        if very_tense_signal:
            fear += 0.16
            anger += 0.10

        if dynamic_signal and high_activation:
            joy += 0.12
            surprise += 0.10

        if low_variation and not high_activation:
            neutral += 0.18
            sadness += 0.08

        # mild default prior so distribution doesn't collapse too aggressively
        neutral += 0.10

        probs = {
            "anger": anger,
            "disgust": disgust,
            "fear": fear,
            "joy": joy,
            "neutral": neutral,
            "sadness": sadness,
            "surprise": surprise,
        }

        total = sum(probs.values())
        if total <= 0:
            return self._neutral_probs()

        return {k: float(v / total) for k, v in probs.items()}

    def _neutral_probs(self) -> dict:
        return {
            "anger": 0.0,
            "disgust": 0.0,
            "fear": 0.0,
            "joy": 0.0,
            "neutral": 1.0,
            "sadness": 0.0,
            "surprise": 0.0,
        }

    def _empty_output(self) -> PerceptionOutput:
        return PerceptionOutput(
            emotion_probs=self._neutral_probs(),
            confidence=0.0,
            quality=0.0,
            source="voice"
        )
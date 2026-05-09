from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class SpeechSegment:
    utterance_id: int
    audio: np.ndarray
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    speech_duration: float
    trailing_silence_sec: float
    total_duration: float


@dataclass(frozen=True)
class VADResult:
    is_speech: bool
    energy: float
    zcr: float
    threshold: float
    noise_floor: float
    state: str
    speech_prob: float
    segment: Optional[SpeechSegment] = None


@dataclass(frozen=True)
class _AudioWindow:
    audio: np.ndarray
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    energy: float
    zcr: float


class VoiceActivityDetector:
    """
    Stateful utterance detector with:
    - adaptive thresholding
    - pre-roll
    - multi-frame speech start confirmation
    - multi-frame tail handling
    - max utterance flushing
    - softer rejection of short weak speech

    This remains heuristic VAD, but is tuned for smoother real-time interaction.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        min_energy_threshold: float = 0.00055,
        activation_ratio: float = 2.2,
        continuation_ratio: float = 1.35,
        silence_end_sec: float = 0.65,
        min_speech_sec: float = 0.22,
        pre_roll_sec: float = 0.35,
        max_utterance_sec: float = 18.0,
        noise_floor_smoothing: float = 0.965,
        min_zcr_for_low_energy: float = 0.015,
        max_zcr_for_low_energy: float = 0.42,
        start_trigger_frames: int = 2,
        start_window_frames: int = 4,
        tail_keepalive_frames: int = 4,
        max_pre_roll_windows: int = 80,
        noise_update_margin: float = 0.82,
        weak_speech_ratio: float = 0.72,
        short_burst_grace_sec: float = 0.18,
    ):
        self.sample_rate = int(sample_rate)
        self.min_energy_threshold = float(min_energy_threshold)
        self.activation_ratio = float(activation_ratio)
        self.continuation_ratio = float(continuation_ratio)
        self.silence_end_sec = float(silence_end_sec)
        self.min_speech_sec = float(min_speech_sec)
        self.pre_roll_sec = float(pre_roll_sec)
        self.max_utterance_sec = float(max_utterance_sec)
        self.noise_floor_smoothing = float(noise_floor_smoothing)
        self.min_zcr_for_low_energy = float(min_zcr_for_low_energy)
        self.max_zcr_for_low_energy = float(max_zcr_for_low_energy)
        self.start_trigger_frames = int(start_trigger_frames)
        self.start_window_frames = int(start_window_frames)
        self.tail_keepalive_frames = int(tail_keepalive_frames)
        self.max_pre_roll_windows = int(max_pre_roll_windows)
        self.noise_update_margin = float(noise_update_margin)
        self.weak_speech_ratio = float(weak_speech_ratio)
        self.short_burst_grace_sec = float(short_burst_grace_sec)

        self._noise_floor = self.min_energy_threshold
        self._active = False
        self._speech_duration = 0.0
        self._silence_duration = 0.0
        self._pre_roll: deque[_AudioWindow] = deque()
        self._active_windows: list[_AudioWindow] = []
        self._start_flags: deque[bool] = deque(maxlen=self.start_window_frames)
        self._tail_speech_hits = 0
        self._next_utterance_id = 1

    def reset(self) -> None:
        self._active = False
        self._speech_duration = 0.0
        self._silence_duration = 0.0
        self._active_windows = []
        self._start_flags.clear()
        self._tail_speech_hits = 0

    def update(
        self,
        chunk: np.ndarray,
        start_frame: int,
        end_frame: int,
        start_time: float,
        end_time: float,
    ) -> VADResult:
        audio = self._freeze_audio(chunk)
        energy, zcr = self._extract_features(audio)

        window = _AudioWindow(
            audio=audio,
            start_frame=int(start_frame),
            end_frame=int(end_frame),
            start_time=float(start_time),
            end_time=float(end_time),
            energy=energy,
            zcr=zcr,
        )

        threshold = self._current_threshold(active=self._active)
        speech_like = self._is_speech_frame(energy=energy, zcr=zcr, threshold=threshold)
        weak_speech_like = self._is_weak_speech_frame(energy=energy, zcr=zcr, threshold=threshold)
        speech_prob = self._speech_probability(energy=energy, zcr=zcr, threshold=threshold)

        if self._active:
            self._active_windows.append(window)

            utterance_duration = self._active_windows[-1].end_time - self._active_windows[0].start_time
            if utterance_duration >= self.max_utterance_sec:
                segment = self._emit_segment()
                return VADResult(
                    is_speech=False,
                    energy=energy,
                    zcr=zcr,
                    threshold=threshold,
                    noise_floor=self._noise_floor,
                    state="speech_max_duration_flush",
                    speech_prob=speech_prob,
                    segment=segment,
                )

            if speech_like:
                self._speech_duration += self._duration(window)
                self._silence_duration = 0.0
                self._tail_speech_hits = self.tail_keepalive_frames
                return VADResult(
                    is_speech=True,
                    energy=energy,
                    zcr=zcr,
                    threshold=threshold,
                    noise_floor=self._noise_floor,
                    state="speech_active",
                    speech_prob=speech_prob,
                )

            if weak_speech_like:
                self._speech_duration += self._duration(window) * 0.8
                self._silence_duration = 0.0
                self._tail_speech_hits = max(1, self.tail_keepalive_frames - 1)
                return VADResult(
                    is_speech=True,
                    energy=energy,
                    zcr=zcr,
                    threshold=threshold,
                    noise_floor=self._noise_floor,
                    state="speech_soft_active",
                    speech_prob=speech_prob,
                )

            if self._tail_speech_hits > 0:
                self._tail_speech_hits -= 1
                self._speech_duration += self._duration(window) * 0.45
                self._silence_duration = 0.0
                return VADResult(
                    is_speech=True,
                    energy=energy,
                    zcr=zcr,
                    threshold=threshold,
                    noise_floor=self._noise_floor,
                    state="speech_tail_keepalive",
                    speech_prob=speech_prob,
                )

            self._silence_duration += self._duration(window)

            if self._silence_duration >= self.silence_end_sec:
                if self._speech_duration >= self.min_speech_sec:
                    segment = self._emit_segment()
                    return VADResult(
                        is_speech=False,
                        energy=energy,
                        zcr=zcr,
                        threshold=threshold,
                        noise_floor=self._noise_floor,
                        state="speech_end",
                        speech_prob=speech_prob,
                        segment=segment,
                    )

                # softer treatment for tiny but plausible speech
                total_active_duration = (
                    self._active_windows[-1].end_time - self._active_windows[0].start_time
                    if self._active_windows else 0.0
                )
                if total_active_duration >= self.short_burst_grace_sec:
                    segment = self._emit_segment()
                    return VADResult(
                        is_speech=False,
                        energy=energy,
                        zcr=zcr,
                        threshold=threshold,
                        noise_floor=self._noise_floor,
                        state="speech_end_short",
                        speech_prob=speech_prob,
                        segment=segment,
                    )

                self.reset()
                self._append_pre_roll(window)
                self._update_noise_floor_if_safe(
                    energy=energy,
                    threshold=threshold,
                    speech_like=speech_like or weak_speech_like,
                )
                return VADResult(
                    is_speech=False,
                    energy=energy,
                    zcr=zcr,
                    threshold=threshold,
                    noise_floor=self._noise_floor,
                    state="discarded_short_burst",
                    speech_prob=speech_prob,
                )

            return VADResult(
                is_speech=False,
                energy=energy,
                zcr=zcr,
                threshold=threshold,
                noise_floor=self._noise_floor,
                state="speech_tail",
                speech_prob=speech_prob,
            )

        # inactive state
        self._append_pre_roll(window)
        self._start_flags.append(speech_like or weak_speech_like)

        if self._start_confirmed():
            self._active = True
            self._speech_duration = sum(
                self._duration(w)
                for w in self._pre_roll
                if self._is_speech_frame(w.energy, w.zcr, threshold)
                or self._is_weak_speech_frame(w.energy, w.zcr, threshold)
            )
            self._speech_duration = max(self._speech_duration, self._duration(window))
            self._silence_duration = 0.0
            self._tail_speech_hits = self.tail_keepalive_frames
            self._active_windows = list(self._pre_roll)
            return VADResult(
                is_speech=True,
                energy=energy,
                zcr=zcr,
                threshold=threshold,
                noise_floor=self._noise_floor,
                state="speech_start",
                speech_prob=speech_prob,
            )

        self._update_noise_floor_if_safe(
            energy=energy,
            threshold=threshold,
            speech_like=speech_like or weak_speech_like,
        )
        return VADResult(
            is_speech=False,
            energy=energy,
            zcr=zcr,
            threshold=threshold,
            noise_floor=self._noise_floor,
            state="silence",
            speech_prob=speech_prob,
        )

    def flush(self) -> Optional[SpeechSegment]:
        if self._active and self._active_windows:
            total_active_duration = self._active_windows[-1].end_time - self._active_windows[0].start_time
            if self._speech_duration >= self.min_speech_sec or total_active_duration >= self.short_burst_grace_sec:
                return self._emit_segment()
        self.reset()
        return None

    def _emit_segment(self) -> SpeechSegment:
        if not self._active_windows:
            self.reset()
            raise RuntimeError("Cannot emit segment: no active windows available.")

        windows = self._active_windows
        utterance_id = self._next_utterance_id
        self._next_utterance_id += 1

        audio = np.concatenate([self._freeze_audio(window.audio) for window in windows], axis=0)
        total_duration = max(0.0, windows[-1].end_time - windows[0].start_time)

        segment = SpeechSegment(
            utterance_id=utterance_id,
            audio=audio,
            start_frame=windows[0].start_frame,
            end_frame=windows[-1].end_frame,
            start_time=windows[0].start_time,
            end_time=windows[-1].end_time,
            speech_duration=self._speech_duration,
            trailing_silence_sec=self._silence_duration,
            total_duration=total_duration,
        )

        self.reset()
        return segment

    def _append_pre_roll(self, window: _AudioWindow) -> None:
        self._pre_roll.append(window)

        if len(self._pre_roll) > self.max_pre_roll_windows:
            self._pre_roll.popleft()

        min_time = window.end_time - self.pre_roll_sec
        while self._pre_roll and self._pre_roll[0].end_time < min_time:
            self._pre_roll.popleft()

    def _update_noise_floor_if_safe(self, energy: float, threshold: float, speech_like: bool) -> None:
        """
        Only update noise floor from windows that are confidently non-speech.
        This avoids drifting upward during weak or transitional speech.
        """
        if speech_like:
            return
        if energy >= threshold * self.noise_update_margin:
            return

        energy = max(0.0, float(energy))
        self._noise_floor = max(
            self.min_energy_threshold * 0.5,
            self.noise_floor_smoothing * self._noise_floor + (1.0 - self.noise_floor_smoothing) * energy,
        )

    def _current_threshold(self, active: bool) -> float:
        ratio = self.continuation_ratio if active else self.activation_ratio
        return max(self.min_energy_threshold, self._noise_floor * ratio)

    def _duration(self, window: _AudioWindow) -> float:
        return max(0.0, window.end_time - window.start_time)

    def _extract_features(self, audio: np.ndarray) -> tuple[float, float]:
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

        if len(audio) == 0:
            return 0.0, 0.0

        energy = float(np.sqrt(np.mean(np.square(audio))))

        if len(audio) > 1:
            signs = np.sign(audio)
            signs[signs == 0] = 1
            zcr = float(np.mean(signs[:-1] != signs[1:]))
        else:
            zcr = 0.0

        return energy, zcr

    def _is_speech_frame(self, energy: float, zcr: float, threshold: float) -> bool:
        if energy >= threshold:
            return True

        low_energy_floor = max(self.min_energy_threshold * 0.7, threshold * 0.6)
        if low_energy_floor <= energy < threshold:
            return self.min_zcr_for_low_energy <= zcr <= self.max_zcr_for_low_energy

        return False

    def _is_weak_speech_frame(self, energy: float, zcr: float, threshold: float) -> bool:
        weak_floor = max(self.min_energy_threshold * 0.55, threshold * self.weak_speech_ratio)
        if weak_floor <= energy < threshold:
            return self.min_zcr_for_low_energy <= zcr <= self.max_zcr_for_low_energy
        return False

    def _speech_probability(self, energy: float, zcr: float, threshold: float) -> float:
        """
        A lightweight confidence proxy for debugging and orchestration.
        Not a calibrated posterior.
        """
        if threshold <= 0:
            return 0.0

        energy_ratio = min(2.0, max(0.0, energy / threshold))
        energy_score = min(1.0, energy_ratio / 1.2)

        if self.min_zcr_for_low_energy <= zcr <= self.max_zcr_for_low_energy:
            zcr_score = 1.0
        else:
            zcr_distance = min(
                abs(zcr - self.min_zcr_for_low_energy),
                abs(zcr - self.max_zcr_for_low_energy),
            )
            zcr_score = max(0.0, 1.0 - (zcr_distance / 0.24))

        return float(max(0.0, min(1.0, 0.72 * energy_score + 0.28 * zcr_score)))

    def _start_confirmed(self) -> bool:
        if len(self._start_flags) < self.start_trigger_frames:
            return False
        return sum(1 for flag in self._start_flags if flag) >= self.start_trigger_frames

    def _freeze_audio(self, audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.copy(arr)
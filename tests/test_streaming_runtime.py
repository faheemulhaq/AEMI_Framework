import unittest
from unittest.mock import patch

import numpy as np

from aemi_core.continuous_stream_manager import ContinuousStreamManager
from aemi_core.stt_manager import STTManager
from aemi_core.voice_activity import VoiceActivityDetector


def make_chunk(amplitude: float, sample_rate: int = 16000, duration_sec: float = 0.05) -> np.ndarray:
    samples = int(sample_rate * duration_sec)
    timeline = np.linspace(0.0, duration_sec, samples, endpoint=False, dtype=np.float32)
    return (amplitude * np.sin(2.0 * np.pi * 220.0 * timeline)).astype(np.float32)


class VoiceActivityDetectorTests(unittest.TestCase):
    def test_emits_single_segment_with_preroll(self):
        detector = VoiceActivityDetector(
            sample_rate=16000,
            min_energy_threshold=0.0008,
            silence_end_sec=0.15,
            min_speech_sec=0.10,
            pre_roll_sec=0.10,
        )

        emitted = []
        frame_cursor = 0
        time_cursor = 0.0

        def feed(chunk: np.ndarray):
            nonlocal frame_cursor, time_cursor

            duration = len(chunk) / detector.sample_rate
            result = detector.update(
                chunk,
                start_frame=frame_cursor,
                end_frame=frame_cursor + len(chunk),
                start_time=time_cursor,
                end_time=time_cursor + duration,
            )
            frame_cursor += len(chunk)
            time_cursor += duration
            if result.segment is not None:
                emitted.append(result.segment)

        silence = np.zeros(800, dtype=np.float32)
        speech = make_chunk(0.02)

        for _ in range(2):
            feed(silence)
        for _ in range(4):
            feed(speech)
        for _ in range(4):
            feed(silence)

        self.assertEqual(len(emitted), 1)
        segment = emitted[0]
        self.assertEqual(segment.utterance_id, 1)
        self.assertLess(segment.start_frame, 1600)
        self.assertGreater(segment.end_frame, 4800)
        self.assertGreater(segment.speech_duration, 0.15)

    def test_discards_short_burst(self):
        detector = VoiceActivityDetector(
            sample_rate=16000,
            min_energy_threshold=0.0008,
            silence_end_sec=0.10,
            min_speech_sec=0.15,
            pre_roll_sec=0.05,
        )

        states = []
        frame_cursor = 0
        time_cursor = 0.0

        for chunk in [make_chunk(0.02), np.zeros(800, dtype=np.float32), np.zeros(800, dtype=np.float32)]:
            duration = len(chunk) / detector.sample_rate
            result = detector.update(
                chunk,
                start_frame=frame_cursor,
                end_frame=frame_cursor + len(chunk),
                start_time=time_cursor,
                end_time=time_cursor + duration,
            )
            states.append(result.state)
            frame_cursor += len(chunk)
            time_cursor += duration

        self.assertIn("discarded_short_burst", states)


class ContinuousStreamManagerTests(unittest.TestCase):
    def test_selects_frame_from_utterance_window(self):
        manager = ContinuousStreamManager(show_camera_window=False)

        frame_a = np.full((2, 2, 3), 10, dtype=np.uint8)
        frame_b = np.full((2, 2, 3), 20, dtype=np.uint8)
        frame_c = np.full((2, 2, 3), 30, dtype=np.uint8)

        manager._store_video_frame(frame_a, captured_at=1.0)
        manager._store_video_frame(frame_b, captured_at=1.5)
        manager._store_video_frame(frame_c, captured_at=2.0)

        selected, frame_time, frame_count = manager.get_frame_for_interval(1.4, 1.6)

        self.assertTrue(np.array_equal(selected, frame_b))
        self.assertEqual(frame_time, 1.5)
        self.assertEqual(frame_count, 1)

    def test_falls_back_to_nearest_frame_when_window_is_empty(self):
        manager = ContinuousStreamManager(show_camera_window=False)

        frame_a = np.full((2, 2, 3), 10, dtype=np.uint8)
        frame_b = np.full((2, 2, 3), 20, dtype=np.uint8)

        manager._store_video_frame(frame_a, captured_at=1.0)
        manager._store_video_frame(frame_b, captured_at=1.8)

        selected, frame_time, frame_count = manager.get_frame_for_interval(2.0, 2.1, max_gap_sec=0.5)

        self.assertTrue(np.array_equal(selected, frame_b))
        self.assertEqual(frame_time, 1.8)
        self.assertEqual(frame_count, 0)


class STTManagerTests(unittest.TestCase):
    def test_segment_id_deduplicates_transcription(self):
        class FakeWhisperModel:
            def __init__(self):
                self.calls = []

            def transcribe(self, audio, **kwargs):
                self.calls.append((np.asarray(audio), kwargs))
                return {"text": "hello world", "language": "en"}

        fake_model = FakeWhisperModel()

        with patch("aemi_core.stt_manager.whisper.load_model", return_value=fake_model):
            manager = STTManager(model_name="base")
            audio = make_chunk(0.02, duration_sec=0.20)

            first = manager.transcribe_segment(audio, segment_id=7)
            duplicate = manager.transcribe_segment(audio, segment_id=7)
            second = manager.transcribe_segment(audio, segment_id=8)

        self.assertEqual(first.text, "hello world")
        self.assertFalse(first.suppressed_duplicate)
        self.assertTrue(duplicate.suppressed_duplicate)
        self.assertEqual(duplicate.text, "")
        self.assertEqual(second.text, "hello world")
        self.assertEqual(len(fake_model.calls), 2)
        self.assertFalse(fake_model.calls[0][1]["condition_on_previous_text"])


if __name__ == "__main__":
    unittest.main()

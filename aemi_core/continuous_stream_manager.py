from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Optional

import cv2
import numpy as np
import sounddevice as sd


@dataclass(frozen=True)
class AudioChunk:
    data: np.ndarray
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass(frozen=True)
class VideoFrame:
    frame_id: int
    frame: np.ndarray
    captured_at: float


@dataclass(frozen=True)
class StreamSnapshot:
    audio: Optional[np.ndarray]
    frame: Optional[np.ndarray]
    start_frame: int = 0
    end_frame: int = 0
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    frame_time: Optional[float] = None


@dataclass(frozen=True)
class UtteranceCapture:
    utterance_id: int
    audio: np.ndarray
    frame: Optional[np.ndarray]
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    frame_time: Optional[float] = None
    video_frame_count: int = 0


class ContinuousStreamManager:
    """
    Low-latency multimodal ingress for AEMI.

    Design goals:
    - audio is emitted as timestamped chunks for event-driven VAD / STT
    - video frames are timestamped and buffered for utterance alignment
    - short bounded history is kept for slicing, diagnostics, and fallback recovery
    - latest live frame is always available for real-time visual inference
    - data handed downstream is immutable/copied
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        audio_buffer_sec: int = 8,
        camera_index: int = 0,
        camera_window_name: str = "AEMI Live Camera",
        audio_chunk_ms: int = 30,
        video_buffer_sec: int = 12,
        show_camera_window: bool = True,
        max_audio_queue_chunks: int = 256,
        target_camera_fps: float = 24.0,
        camera_width: Optional[int] = 640,
        camera_height: Optional[int] = 480,
    ):
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.audio_buffer_sec = int(audio_buffer_sec)
        self.camera_index = int(camera_index)
        self.camera_window_name = camera_window_name
        self.audio_chunk_ms = int(audio_chunk_ms)
        self.video_buffer_sec = int(max(video_buffer_sec, audio_buffer_sec))
        self.show_camera_window = bool(show_camera_window)
        self.max_audio_queue_chunks = int(max_audio_queue_chunks)
        self.target_camera_fps = float(max(1.0, target_camera_fps))
        self.camera_width = camera_width
        self.camera_height = camera_height

        self.audio_lock = threading.Lock()
        self.audio_history: deque[AudioChunk] = deque()
        self._audio_history_frames = 0
        self._next_audio_frame = 0
        self.audio_queue: Queue[AudioChunk] = Queue(maxsize=self.max_audio_queue_chunks)
        self._dropped_audio_chunks = 0

        self.frame_lock = threading.Lock()
        self.frame_history: deque[VideoFrame] = deque()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_time: Optional[float] = None
        self._next_frame_id = 0
        self._dropped_video_frames = 0

        self.running = False
        self.audio_stream = None
        self.camera_thread = None
        self.cap = None
        self._audio_ready = threading.Event()
        self._video_ready = threading.Event()
        self._stop_requested = threading.Event()

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _safe_copy_audio(self, audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.copy(arr)

    def _safe_copy_frame(self, frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if frame is None:
            return None
        return np.asarray(frame).copy()

    # -------------------------------------------------------------------------
    # Audio path
    # -------------------------------------------------------------------------

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[ContinuousStreamManager] audio status: {status}")

        if not self.running or self._stop_requested.is_set():
            return

        if indata is None or len(indata) == 0:
            return

        if self.channels > 1 and getattr(indata, "ndim", 1) == 2:
            mono = np.asarray(indata[:, 0], dtype=np.float32)
        else:
            mono = np.asarray(indata, dtype=np.float32).reshape(-1)

        callback_end_time = time.monotonic()
        self._store_audio_chunk(mono, end_time=callback_end_time)

    def _store_audio_chunk(self, mono: np.ndarray, end_time: Optional[float] = None) -> None:
        mono = self._safe_copy_audio(mono)
        if mono.size == 0:
            return

        end_time = float(end_time if end_time is not None else time.monotonic())
        duration_sec = len(mono) / float(self.sample_rate)
        start_time = end_time - duration_sec

        with self.audio_lock:
            start_frame = self._next_audio_frame
            end_frame = start_frame + len(mono)

            chunk = AudioChunk(
                data=mono,
                start_frame=start_frame,
                end_frame=end_frame,
                start_time=start_time,
                end_time=end_time,
            )

            self._next_audio_frame = end_frame
            self.audio_history.append(chunk)
            self._audio_history_frames += len(mono)

            max_history_frames = self.sample_rate * self.audio_buffer_sec
            while self.audio_history and self._audio_history_frames > max_history_frames:
                expired = self.audio_history.popleft()
                self._audio_history_frames -= len(expired.data)

        try:
            self.audio_queue.put_nowait(chunk)
        except Full:
            try:
                _ = self.audio_queue.get_nowait()
            except Empty:
                pass

            try:
                self.audio_queue.put_nowait(chunk)
            except Full:
                self._dropped_audio_chunks += 1

        self._audio_ready.set()

    # -------------------------------------------------------------------------
    # Video path
    # -------------------------------------------------------------------------

    def _store_video_frame(self, frame: np.ndarray, captured_at: Optional[float] = None) -> None:
        frame_copy = self._safe_copy_frame(frame)
        if frame_copy is None:
            return

        captured_at = float(captured_at if captured_at is not None else time.monotonic())

        with self.frame_lock:
            self._next_frame_id += 1
            video_frame = VideoFrame(
                frame_id=self._next_frame_id,
                frame=frame_copy,
                captured_at=captured_at,
            )
            self.frame_history.append(video_frame)
            self.latest_frame = frame_copy
            self.latest_frame_time = captured_at

            min_valid_time = captured_at - self.video_buffer_sec
            while self.frame_history and self.frame_history[0].captured_at < min_valid_time:
                self.frame_history.popleft()

        self._video_ready.set()

    def _configure_camera(self) -> None:
        if self.cap is None:
            return

        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if self.camera_width is not None:
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.camera_width))
            except Exception:
                pass

        if self.camera_height is not None:
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.camera_height))
            except Exception:
                pass

        try:
            self.cap.set(cv2.CAP_PROP_FPS, self.target_camera_fps)
        except Exception:
            pass

    def _camera_loop(self):
        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            print("[ContinuousStreamManager] camera could not be opened.")
            self.running = False
            return

        self._configure_camera()

        min_frame_interval = 1.0 / self.target_camera_fps
        last_frame_time = 0.0

        while self.running and not self._stop_requested.is_set():
            now = time.monotonic()
            elapsed = now - last_frame_time
            if elapsed < min_frame_interval:
                time.sleep(min(0.003, min_frame_interval - elapsed))
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            captured_at = time.monotonic()
            last_frame_time = captured_at
            self._store_video_frame(frame, captured_at=captured_at)

            if self.show_camera_window:
                try:
                    cv2.imshow(self.camera_window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        print("[ContinuousStreamManager] ESC pressed. Stopping stream.")
                        self.running = False
                        self._stop_requested.set()
                        break
                except cv2.error as exc:
                    print(f"[ContinuousStreamManager] camera window disabled: {exc}")
                    self.show_camera_window = False

        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        except Exception:
            pass

        if self.show_camera_window:
            try:
                cv2.destroyWindow(self.camera_window_name)
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def start(self):
        if self.running:
            return

        self.running = True
        self._stop_requested.clear()
        self._audio_ready.clear()
        self._video_ready.clear()

        blocksize = max(1, int(self.sample_rate * (self.audio_chunk_ms / 1000.0)))

        self.audio_stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=blocksize,
            latency="low",
            callback=self._audio_callback,
        )
        self.audio_stream.start()

        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()

        print("[ContinuousStreamManager] audio + camera streaming started.")

    def stop(self):
        self._stop_requested.set()
        self.running = False

        try:
            if self.audio_stream is not None:
                self.audio_stream.stop()
                self.audio_stream.close()
                self.audio_stream = None
        except Exception as exc:
            print(f"[ContinuousStreamManager] audio stop error: {exc}")

        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        except Exception as exc:
            print(f"[ContinuousStreamManager] camera release error: {exc}")

        try:
            if self.camera_thread is not None and self.camera_thread.is_alive():
                self.camera_thread.join(timeout=1.5)
        except Exception as exc:
            print(f"[ContinuousStreamManager] camera thread join error: {exc}")

        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass

        self._drain_audio_queue()
        print("[ContinuousStreamManager] streaming stopped.")

    def _drain_audio_queue(self) -> None:
        while True:
            try:
                self.audio_queue.get_nowait()
            except Empty:
                break

    def wait_until_ready(self, seconds: float = 2.0) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._audio_ready.is_set() and self._video_ready.is_set():
                return True
            time.sleep(0.01)
        return self._audio_ready.is_set()

    # -------------------------------------------------------------------------
    # Event-driven consumption
    # -------------------------------------------------------------------------

    def read_audio_chunk(self, timeout: float = 0.25) -> Optional[AudioChunk]:
        try:
            return self.audio_queue.get(timeout=timeout)
        except Empty:
            return None

    # -------------------------------------------------------------------------
    # Snapshot / polling compatibility helpers
    # -------------------------------------------------------------------------

    def get_snapshot(self, window_sec: float = 3.0) -> StreamSnapshot:
        audio_needed = int(window_sec * self.sample_rate)

        with self.audio_lock:
            if not self.audio_history:
                audio = None
                start_frame = self._next_audio_frame
                end_frame = self._next_audio_frame
                start_time = None
                end_time = None
            else:
                chunks: list[np.ndarray] = []
                selected_start_frame = None
                selected_start_time = None
                selected_end_time = None
                remaining = audio_needed

                for chunk in reversed(self.audio_history):
                    if remaining <= 0:
                        break

                    if len(chunk.data) <= remaining:
                        chunks.append(chunk.data)
                        selected_start_frame = chunk.start_frame
                        selected_start_time = chunk.start_time
                    else:
                        tail = chunk.data[-remaining:]
                        chunks.append(np.copy(tail))
                        selected_start_frame = chunk.end_frame - len(tail)
                        selected_start_time = chunk.end_time - (len(tail) / float(self.sample_rate))
                        remaining = 0
                        selected_end_time = self.audio_history[-1].end_time
                        break

                    selected_end_time = self.audio_history[-1].end_time
                    remaining -= len(chunk.data)

                chunks.reverse()
                audio = np.concatenate(chunks, axis=0) if chunks else None
                start_frame = selected_start_frame if selected_start_frame is not None else self._next_audio_frame
                end_frame = self._next_audio_frame
                start_time = selected_start_time
                end_time = selected_end_time

        frame, frame_time, _ = self.get_frame_for_interval(
            start_time=time.monotonic() - window_sec,
            end_time=time.monotonic(),
        )

        return StreamSnapshot(
            audio=audio,
            frame=frame,
            start_frame=start_frame,
            end_frame=end_frame,
            start_time=start_time,
            end_time=end_time,
            frame_time=frame_time,
        )

    def get_audio_since(self, last_frame: int) -> StreamSnapshot:
        chunks: list[np.ndarray] = []
        start_frame: Optional[int] = None
        end_frame = last_frame
        start_time: Optional[float] = None
        end_time: Optional[float] = None

        with self.audio_lock:
            for chunk in self.audio_history:
                if chunk.end_frame <= last_frame:
                    continue

                if chunk.start_frame < last_frame:
                    offset = last_frame - chunk.start_frame
                    sliced = np.copy(chunk.data[offset:])
                    sliced_start_frame = last_frame
                    sliced_start_time = chunk.start_time + (offset / float(self.sample_rate))
                    chunks.append(sliced)

                    if start_frame is None:
                        start_frame = sliced_start_frame
                        start_time = sliced_start_time
                else:
                    chunks.append(np.copy(chunk.data))
                    if start_frame is None:
                        start_frame = chunk.start_frame
                        start_time = chunk.start_time

                end_frame = max(end_frame, chunk.end_frame)
                end_time = chunk.end_time

        audio = np.concatenate(chunks, axis=0) if chunks else None

        with self.frame_lock:
            frame = self._safe_copy_frame(self.latest_frame)
            frame_time = self.latest_frame_time

        return StreamSnapshot(
            audio=audio,
            frame=frame,
            start_frame=start_frame if start_frame is not None else last_frame,
            end_frame=end_frame,
            start_time=start_time,
            end_time=end_time,
            frame_time=frame_time,
        )

    # -------------------------------------------------------------------------
    # Video alignment
    # -------------------------------------------------------------------------

    def get_frame_for_interval(
        self,
        start_time: float,
        end_time: float,
        max_gap_sec: float = 0.75,
    ) -> tuple[Optional[np.ndarray], Optional[float], int]:
        midpoint = (start_time + end_time) / 2.0

        with self.frame_lock:
            history = list(self.frame_history)
            latest_time = self.latest_frame_time
            latest_frame = self._safe_copy_frame(self.latest_frame)

        in_window = [frame for frame in history if start_time <= frame.captured_at <= end_time]
        if in_window:
            selected = min(in_window, key=lambda frame: abs(frame.captured_at - midpoint))
            return self._safe_copy_frame(selected.frame), selected.captured_at, len(in_window)

        if history:
            nearest = min(history, key=lambda frame: abs(frame.captured_at - midpoint))
            if abs(nearest.captured_at - midpoint) <= max_gap_sec:
                return self._safe_copy_frame(nearest.frame), nearest.captured_at, 0

        return latest_frame, latest_time, 0

    def build_utterance_capture(
        self,
        utterance_id: int,
        audio: np.ndarray,
        start_frame: int,
        end_frame: int,
        start_time: float,
        end_time: float,
    ) -> UtteranceCapture:
        frame, frame_time, frame_count = self.get_frame_for_interval(
            start_time=start_time,
            end_time=end_time,
        )
        return UtteranceCapture(
            utterance_id=int(utterance_id),
            audio=self._safe_copy_audio(audio),
            frame=frame,
            start_frame=int(start_frame),
            end_frame=int(end_frame),
            start_time=float(start_time),
            end_time=float(end_time),
            frame_time=frame_time,
            video_frame_count=int(frame_count),
        )

    # -------------------------------------------------------------------------
    # Live latest-frame helpers
    # -------------------------------------------------------------------------

    def get_latest_frame(self) -> tuple[Optional[np.ndarray], Optional[float]]:
        with self.frame_lock:
            return self._safe_copy_frame(self.latest_frame), self.latest_frame_time

    def get_latest_video_frame(self) -> Optional[VideoFrame]:
        with self.frame_lock:
            if self.latest_frame is None or self.latest_frame_time is None:
                return None
            return VideoFrame(
                frame_id=self._next_frame_id,
                frame=self._safe_copy_frame(self.latest_frame),
                captured_at=float(self.latest_frame_time),
            )

    def has_live_frame(self) -> bool:
        with self.frame_lock:
            return self.latest_frame is not None

    def get_latest_frame_id(self) -> int:
        with self.frame_lock:
            return int(self._next_frame_id)

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    def get_runtime_stats(self) -> dict:
        with self.audio_lock:
            audio_history_chunks = len(self.audio_history)
            audio_history_frames = self._audio_history_frames
            latest_audio_frame = self._next_audio_frame

        with self.frame_lock:
            video_history_frames = len(self.frame_history)
            latest_frame_time = self.latest_frame_time
            latest_frame_id = self._next_frame_id

        return {
            "running": self.running,
            "audio_queue_size": self.audio_queue.qsize(),
            "audio_history_chunks": audio_history_chunks,
            "audio_history_frames": audio_history_frames,
            "latest_audio_frame": latest_audio_frame,
            "video_history_frames": video_history_frames,
            "latest_frame_time": latest_frame_time,
            "latest_frame_id": latest_frame_id,
            "dropped_audio_chunks": self._dropped_audio_chunks,
            "dropped_video_frames": self._dropped_video_frames,
        }
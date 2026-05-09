import threading
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import sounddevice as sd


@dataclass
class MultimodalCaptureResult:
    audio: Optional[np.ndarray]
    frame: Optional[np.ndarray]


def capture_multimodal_input(
    duration_sec: float = 2.5,
    sample_rate: int = 16000,
    camera_index: int = 0
) -> MultimodalCaptureResult:
    """
    Capture audio and video in the same time window.

    Returns:
        MultimodalCaptureResult(audio=<numpy array or None>,
                                frame=<numpy array or None>)
    """
    audio_result = {"data": None}
    frame_result = {"data": None}

    def capture_audio():
        try:
            frames = int(duration_sec * sample_rate)
            recording = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=1,
                dtype="float32"
            )
            sd.wait()
            audio_result["data"] = recording.flatten()
        except Exception as e:
            print(f"[MultimodalCapture] audio failed: {e}")
            audio_result["data"] = None

    def capture_video():
        cap = None
        try:
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                print("[MultimodalCapture] camera could not be opened.")
                frame_result["data"] = None
                return

            # warm up a few frames
            best_frame = None
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None:
                    best_frame = frame

            frame_result["data"] = best_frame
        except Exception as e:
            print(f"[MultimodalCapture] video failed: {e}")
            frame_result["data"] = None
        finally:
            if cap is not None:
                cap.release()

    audio_thread = threading.Thread(target=capture_audio)
    video_thread = threading.Thread(target=capture_video)

    audio_thread.start()
    video_thread.start()

    audio_thread.join()
    video_thread.join()

    return MultimodalCaptureResult(
        audio=audio_result["data"],
        frame=frame_result["data"]
    )
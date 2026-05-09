from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict
from collections import deque

import cv2
import numpy as np

from aemi_core.text_emotion_model import PerceptionOutput


EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]


@dataclass(frozen=True)
class VideoFeatures:
    face_detected: bool
    face_area_ratio: float

    brightness: float
    contrast: float
    sharpness: float

    horizontal_asymmetry: float
    edge_density: float
    upper_half_intensity: float
    lower_half_intensity: float


@dataclass(frozen=True)
class VisualState:
    label: str
    confidence: float
    advice: str


@dataclass
class FaceTrack:
    track_id: int
    bbox: Tuple[int, int, int, int]
    dominant_emotion: str
    emotion_confidence: float
    quality: float
    smoothed_probs: Dict[str, float]

    frames_seen: int = 0
    stable_frames: int = 0
    missed_frames: int = 0
    last_center: Tuple[int, int] = (0, 0)
    prob_history: deque = field(default_factory=lambda: deque(maxlen=10))

    user_id: Optional[str] = None
    user_name: Optional[str] = None
    identity_confidence: float = 0.0

    visual_state_label: str = "uncertain"
    visual_state_confidence: float = 0.0
    visual_state_advice: str = "Expression unclear."


class VideoPerceptionOutput(PerceptionOutput):
    def __init__(
        self,
        emotion_probs: dict,
        confidence: float,
        quality: float,
        source: str,
        annotated_frame: Optional[np.ndarray] = None,
        face_tracks: Optional[List[FaceTrack]] = None,
        primary_face_id: Optional[int] = None,
        primary_bbox: Optional[Tuple[int, int, int, int]] = None,
    ):
        super().__init__(
            emotion_probs=emotion_probs,
            confidence=confidence,
            quality=quality,
            source=source,
        )
        self.annotated_frame = annotated_frame
        self.face_tracks = face_tracks or []
        self.primary_face_id = primary_face_id
        self.primary_bbox = primary_bbox


class VideoEmotionModel:
    """
    Live video emotion model with:
    - face detection
    - centroid-based tracking
    - per-face emotion estimate
    - higher-level visual state inference
    - live overlay with identity/name hook

    Design rule:
    - all tracked faces are drawn for user trust
    - only a stable primary face contributes to fusion output
    """

    def __init__(
        self,
        camera_index: int = 0,
        max_missed_frames: int = 12,
        match_distance_px: float = 85.0,
        min_face_size: Tuple[int, int] = (80, 80),
        display_min_confidence: float = 0.45,
        min_track_quality_for_new: float = 0.42,
        min_stable_frames_for_primary: int = 3,
    ):
        self.camera_index = camera_index
        self.available = True

        self.max_missed_frames = int(max_missed_frames)
        self.match_distance_px = float(match_distance_px)
        self.min_face_size = tuple(min_face_size)
        self.display_min_confidence = float(display_min_confidence)
        self.min_track_quality_for_new = float(min_track_quality_for_new)
        self.min_stable_frames_for_primary = int(min_stable_frames_for_primary)

        self._process_every_n_frames = 2
        self._last_result: Optional[VideoPerceptionOutput] = None

        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        if self.face_detector.empty():
            self.available = False
            print("[VideoEmotionModel] failed to load Haar cascade face detector.")

        self._tracks: Dict[int, FaceTrack] = {}
        self._next_track_id = 1
        self._frame_index = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, frame: Optional[np.ndarray] = None) -> VideoPerceptionOutput:
        try:
            if not self.available:
                return self._empty_output(frame)

            if frame is None:
                frame = self.get_live_frame()

            if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                return self._empty_output(frame)

            self._frame_index += 1

            if self._frame_index % self._process_every_n_frames != 0:
                if self._last_result is not None:
                    return self._last_result
                return self._empty_output(frame)

            annotated = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            detections = self._detect_faces(gray)
            self._update_tracks(gray, detections)

            face_tracks = list(self._tracks.values())
            primary_track = self._select_primary_track(face_tracks, frame.shape)

            annotated = self._draw_tracks(annotated, face_tracks)

            if primary_track is None:
                result = self._empty_output(annotated)
                self._last_result = result
                return result

            result = VideoPerceptionOutput(
                emotion_probs=dict(primary_track.smoothed_probs),
                confidence=float(primary_track.emotion_confidence),
                quality=float(primary_track.quality),
                source="video",
                annotated_frame=annotated,
                face_tracks=face_tracks,
                primary_face_id=primary_track.track_id,
                primary_bbox=primary_track.bbox,
            )
            self._last_result = result
            return result

        except Exception as e:
            print(f"[VideoEmotionModel] fallback due to error: {e}")
            return self._empty_output(frame)

    def get_live_frame(self) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            self.available = False
            print("[VideoEmotionModel] camera could not be opened.")
            return None

        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            self.available = False
            print("[VideoEmotionModel] failed to capture frame.")
            return None

        return frame

    def bind_identity_to_track(
        self,
        track_id: int,
        user_id: str,
        user_name: str,
        identity_confidence: float = 1.0,
    ) -> bool:
        track = self._tracks.get(track_id)
        if track is None:
            return False

        track.user_id = user_id
        track.user_name = user_name
        track.identity_confidence = float(identity_confidence)
        return True

    def clear_identity_for_track(self, track_id: int) -> bool:
        track = self._tracks.get(track_id)
        if track is None:
            return False

        track.user_id = None
        track.user_name = None
        track.identity_confidence = 0.0
        return True

    def get_track(self, track_id: int) -> Optional[FaceTrack]:
        return self._tracks.get(track_id)

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def _detect_faces(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        if gray is None or gray.size == 0:
            return []

        frame_h, frame_w = gray.shape[:2]

        # low-light robust preprocessing
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)

        faces = self.face_detector.detectMultiScale(
            enhanced,
            scaleFactor=1.08,
            minNeighbors=7,
            minSize=self.min_face_size,
        )

        filtered: List[Tuple[int, int, int, int]] = []

        for f in faces:
            x, y, w, h = map(int, f)

            if w < self.min_face_size[0] or h < self.min_face_size[1]:
                continue

            if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h:
                continue

            ratio = w / float(max(h, 1))
            if ratio < 0.70 or ratio > 1.45:
                continue

            area_ratio = (w * h) / float(max(frame_w * frame_h, 1))
            if area_ratio < 0.018 or area_ratio > 0.45:
                continue

            roi = enhanced[y:y + h, x:x + w]
            if roi.size == 0:
                continue

            mean_brightness = float(np.mean(roi))
            contrast = float(np.std(roi))
            sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())

            # reject flat walls / dark blobs / noisy false faces
            if mean_brightness < 28:
                continue
            if contrast < 20:
                continue
            if sharpness < 18:
                continue

            filtered.append((x, y, w, h))

        return filtered

    # ------------------------------------------------------------------
    # Tracking
    # ------------------------------------------------------------------

    def _update_tracks(self, gray: np.ndarray, detections: List[Tuple[int, int, int, int]]) -> None:
        assigned_track_ids = set()
        existing_tracks = list(self._tracks.items())

        for bbox in detections:
            center = self._bbox_center(bbox)

            best_track_id = None
            best_dist = float("inf")

            for track_id, track in existing_tracks:
                if track_id in assigned_track_ids:
                    continue

                dist = self._euclidean(center, track.last_center)
                if dist < best_dist and dist <= self.match_distance_px:
                    best_dist = dist
                    best_track_id = track_id

            emotion_probs, confidence, quality, visual_state = self._analyze_face(gray, bbox)

            if best_track_id is not None:
                track = self._tracks[best_track_id]

                previous_bbox = track.bbox
                prev_center = track.last_center
                prev_w = previous_bbox[2]
                prev_h = previous_bbox[3]

                size_change = abs(bbox[2] - prev_w) + abs(bbox[3] - prev_h)
                center_shift = self._euclidean(center, prev_center)

                track.bbox = bbox
                track.last_center = center
                track.frames_seen += 1
                track.missed_frames = 0
                track.quality = quality

                if center_shift <= self.match_distance_px * 0.55 and size_change <= max(prev_w, prev_h) * 0.35:
                    track.stable_frames += 1
                else:
                    track.stable_frames = max(1, track.stable_frames - 1)

                track.prob_history.append(emotion_probs)
                track.smoothed_probs = self._smooth_probs(track.prob_history)
                track.dominant_emotion = max(track.smoothed_probs.items(), key=lambda kv: kv[1])[0]
                track.emotion_confidence = float(track.smoothed_probs[track.dominant_emotion])
                track.visual_state_label = visual_state.label
                track.visual_state_confidence = visual_state.confidence
                track.visual_state_advice = visual_state.advice
                assigned_track_ids.add(best_track_id)
            else:
                if quality < self.min_track_quality_for_new:
                    continue

                track_id = self._next_track_id
                self._next_track_id += 1

                history = deque(maxlen=10)
                history.append(emotion_probs)
                smoothed = self._smooth_probs(history)

                self._tracks[track_id] = FaceTrack(
                    track_id=track_id,
                    bbox=bbox,
                    dominant_emotion=max(smoothed.items(), key=lambda kv: kv[1])[0],
                    emotion_confidence=float(max(smoothed.values())),
                    quality=quality,
                    smoothed_probs=smoothed,
                    frames_seen=1,
                    stable_frames=1,
                    missed_frames=0,
                    last_center=center,
                    prob_history=history,
                    visual_state_label=visual_state.label,
                    visual_state_confidence=visual_state.confidence,
                    visual_state_advice=visual_state.advice,
                )
                assigned_track_ids.add(track_id)

        to_delete = []
        for track_id, track in self._tracks.items():
            if track_id not in assigned_track_ids:
                track.missed_frames += 1
                if track.missed_frames > self.max_missed_frames:
                    to_delete.append(track_id)

        for track_id in to_delete:
            del self._tracks[track_id]

    def _select_primary_track(
        self,
        tracks: List[FaceTrack],
        frame_shape: Tuple[int, ...],
    ) -> Optional[FaceTrack]:
        if not tracks:
            return None

        frame_h, frame_w = frame_shape[:2]
        frame_cx, frame_cy = frame_w / 2.0, frame_h / 2.0

        stable_tracks = [
            t for t in tracks
            if t.quality >= 0.35 and t.stable_frames >= self.min_stable_frames_for_primary
        ]
        candidate_tracks = stable_tracks if stable_tracks else tracks

        def score(track: FaceTrack) -> float:
            x, y, w, h = track.bbox
            area = w * h
            cx, cy = track.last_center
            center_dist = np.hypot(cx - frame_cx, cy - frame_cy)
            center_bonus = max(0.0, 1.0 - center_dist / max(frame_w, frame_h))
            identity_bonus = 0.18 if track.user_name else 0.0
            stability_bonus = min(track.stable_frames / 8.0, 1.0) * 0.18

            return (
                0.28 * min(area / float(frame_w * frame_h), 1.0)
                + 0.22 * track.quality
                + 0.12 * track.emotion_confidence
                + 0.10 * center_bonus
                + identity_bonus
                + stability_bonus
            )

        return max(candidate_tracks, key=score)

    # ------------------------------------------------------------------
    # Face analysis
    # ------------------------------------------------------------------

    def _analyze_face(
        self,
        gray: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[Dict[str, float], float, float, VisualState]:
        features = self._extract_features_from_bbox(gray, bbox)
        quality = self._estimate_quality(features)

        if quality <= 0.05:
            return self._neutral_probs(), 0.0, 0.0, VisualState(
                label="uncertain",
                confidence=0.0,
                advice="No clear expression."
            )

        emotion_probs = self._infer_emotions(features)
        confidence = self._estimate_confidence(features, quality)
        visual_state = self._infer_visual_state(features, emotion_probs)

        dominant_emotion = max(emotion_probs.items(), key=lambda kv: kv[1])[0]
        dominant_prob = float(emotion_probs[dominant_emotion])

        if confidence < 0.15:
            for k in emotion_probs:
                emotion_probs[k] *= 0.6
            emotion_probs["neutral"] += 0.4
            total = sum(emotion_probs.values())
            if total > 0:
                emotion_probs = {k: float(v / total) for k, v in emotion_probs.items()}

            if visual_state.confidence < 0.45:
                visual_state = VisualState(
                    label="uncertain",
                    confidence=visual_state.confidence,
                    advice="Expression unclear."
                )

        if dominant_prob < 0.08:
            for k in emotion_probs:
                emotion_probs[k] *= 0.7
            emotion_probs["neutral"] += 0.3
            total = sum(emotion_probs.values())
            if total > 0:
                emotion_probs = {k: float(v / total) for k, v in emotion_probs.items()}

        return emotion_probs, confidence, quality, visual_state

    def _extract_features_from_bbox(
        self,
        gray: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> VideoFeatures:
        x, y, w, h = bbox

        frame_h, frame_w = gray.shape[:2]
        frame_area = float(max(1, frame_h * frame_w))
        face_area_ratio = float((w * h) / frame_area)

        face_roi = gray[y:y + h, x:x + w]
        if face_roi.size == 0:
            return self._empty_features()

        face_roi = cv2.equalizeHist(face_roi)

        brightness = float(np.mean(face_roi))
        contrast = float(np.std(face_roi))
        sharpness = float(cv2.Laplacian(face_roi, cv2.CV_64F).var())

        roi_h, roi_w = face_roi.shape[:2]

        left = face_roi[:, : roi_w // 2] if roi_w >= 2 else face_roi
        right = face_roi[:, roi_w // 2:] if roi_w >= 2 else face_roi

        left_mean = float(np.mean(left)) if left.size > 0 else 0.0
        right_mean = float(np.mean(right)) if right.size > 0 else 0.0
        horizontal_asymmetry = abs(left_mean - right_mean) / 255.0

        edges = cv2.Canny(face_roi, 80, 160)
        edge_density = float(np.mean(edges > 0)) if edges.size > 0 else 0.0

        upper = face_roi[: roi_h // 2, :] if roi_h >= 2 else face_roi
        lower = face_roi[roi_h // 2:, :] if roi_h >= 2 else face_roi

        upper_half_intensity = float(np.mean(upper)) / 255.0 if upper.size > 0 else 0.0
        lower_half_intensity = float(np.mean(lower)) / 255.0 if lower.size > 0 else 0.0

        return VideoFeatures(
            face_detected=True,
            face_area_ratio=face_area_ratio,
            brightness=brightness,
            contrast=contrast,
            sharpness=sharpness,
            horizontal_asymmetry=horizontal_asymmetry,
            edge_density=edge_density,
            upper_half_intensity=upper_half_intensity,
            lower_half_intensity=lower_half_intensity,
        )

    def _empty_features(self) -> VideoFeatures:
        return VideoFeatures(
            face_detected=False,
            face_area_ratio=0.0,
            brightness=0.0,
            contrast=0.0,
            sharpness=0.0,
            horizontal_asymmetry=0.0,
            edge_density=0.0,
            upper_half_intensity=0.0,
            lower_half_intensity=0.0,
        )

    # ------------------------------------------------------------------
    # Quality / confidence
    # ------------------------------------------------------------------

    def _estimate_quality(self, features: VideoFeatures) -> float:
        if not features.face_detected:
            return 0.0

        face_score = float(np.clip(features.face_area_ratio / 0.08, 0.0, 1.0))

        if features.brightness < 40 or features.brightness > 220:
            brightness_score = 0.25
        elif 65 <= features.brightness <= 190:
            brightness_score = 1.0
        else:
            brightness_score = 0.65

        contrast_score = float(np.clip(features.contrast / 38.0, 0.0, 1.0))
        sharpness_score = float(np.clip(features.sharpness / 120.0, 0.0, 1.0))

        quality = (
            0.32 * face_score
            + 0.18 * brightness_score
            + 0.20 * contrast_score
            + 0.30 * sharpness_score
        )
        return float(np.clip(quality, 0.0, 1.0))

    def _estimate_confidence(self, features: VideoFeatures, quality: float) -> float:
        if not features.face_detected:
            return 0.0

        expression_signal = float(np.clip(
            0.45 * features.edge_density
            + 0.35 * features.horizontal_asymmetry
            + 0.20 * abs(features.upper_half_intensity - features.lower_half_intensity),
            0.0,
            1.0
        ))

        confidence = 0.70 * quality + 0.30 * expression_signal
        return float(np.clip(confidence, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Emotion inference
    # ------------------------------------------------------------------

    def _infer_emotions(self, features: VideoFeatures) -> dict:
        if not features.face_detected:
            return self._neutral_probs()

        joy = 0.0
        sadness = 0.0
        anger = 0.0
        fear = 0.0
        surprise = 0.0
        disgust = 0.0
        neutral = 0.15

        brightness = features.brightness
        contrast = features.contrast
        sharpness = features.sharpness
        asym = features.horizontal_asymmetry
        edge_density = features.edge_density
        upper_lower_gap = abs(features.upper_half_intensity - features.lower_half_intensity)

        expressive_face = edge_density > 0.06 or asym > 0.04 or upper_lower_gap > 0.04
        low_expression = edge_density < 0.04 and asym < 0.03 and upper_lower_gap < 0.03

        if brightness > 115 and expressive_face:
            joy += 0.22
            surprise += 0.12

        if brightness < 110 and contrast < 35:
            sadness += 0.25
            neutral += 0.15

        if contrast > 35 and asym > 0.04:
            anger += 0.18
            surprise += 0.06

        if edge_density > 0.07:
            fear += 0.14
            surprise += 0.10

        if low_expression:
            neutral += 0.25

        if sharpness > 100 and expressive_face:
            surprise += 0.08
            joy += 0.05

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

    def _infer_visual_state(self, features: VideoFeatures, emotion_probs: Dict[str, float]) -> VisualState:
        neutral = float(emotion_probs.get("neutral", 0.0))
        sadness = float(emotion_probs.get("sadness", 0.0))
        joy = float(emotion_probs.get("joy", 0.0))
        fear = float(emotion_probs.get("fear", 0.0))
        anger = float(emotion_probs.get("anger", 0.0))
        surprise = float(emotion_probs.get("surprise", 0.0))

        sleepy_score = 0.0
        if features.brightness < 105:
            sleepy_score += 0.20
        if features.contrast < 28:
            sleepy_score += 0.20
        if features.edge_density < 0.045:
            sleepy_score += 0.25
        if features.sharpness < 45:
            sleepy_score += 0.20
        if neutral > 0.55 and features.upper_half_intensity < 0.48:
            sleepy_score += 0.15

        sleepy_score = min(1.0, sleepy_score)

        if sleepy_score >= 0.55:
            return VisualState(
                label="sleepy",
                confidence=sleepy_score,
                advice="You look sleepy. Take some rest."
            )

        if features.edge_density < 0.05 and features.sharpness < 50 and neutral > 0.5:
            return VisualState(
                label="mentally_tired",
                confidence=0.60,
                advice="You seem mentally tired — maybe take a short break."
            )

        if sadness >= 0.35:
            return VisualState(
                label="low",
                confidence=sadness,
                advice="You seem a bit low right now."
            )

        if anger >= 0.28 or fear >= 0.28:
            return VisualState(
                label="stressed",
                confidence=max(anger, fear),
                advice="You seem tense or stressed."
            )

        if joy >= 0.30:
            return VisualState(
                label="positive",
                confidence=joy,
                advice="You look positive and engaged."
            )

        if neutral >= 0.45:
            return VisualState(
                label="calm",
                confidence=neutral,
                advice="You look calm."
            )

        if surprise >= 0.28:
            return VisualState(
                label="alert",
                confidence=surprise,
                advice="You look alert."
            )

        return VisualState(
            label="uncertain",
            confidence=0.25,
            advice="Expression unclear."
        )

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

    # ------------------------------------------------------------------
    # Drawing / smoothing helpers
    # ------------------------------------------------------------------

    def _smooth_probs(self, history: deque) -> Dict[str, float]:
        if not history:
            return self._neutral_probs()

        accum = {k: 0.0 for k in EMOTION_LABELS}
        n = len(history)

        for probs in history:
            for k in EMOTION_LABELS:
                accum[k] += float(probs.get(k, 0.0))

        return {k: accum[k] / n for k in EMOTION_LABELS}

    def _format_top_emotions(self, probs: Dict[str, float], top_k: int = 3) -> str:
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        ranked = [(k, v) for k, v in ranked if v > 0.05][:top_k]

        if not ranked:
            return "neutral 100%"

        return " | ".join(f"{k} {int(round(v * 100))}%" for k, v in ranked)

    def _draw_tracks(self, frame: np.ndarray, tracks: List[FaceTrack]) -> np.ndarray:
        out = frame.copy()

        if not tracks:
            cv2.putText(
                out,
                "No face detected",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            return out

        for track in tracks:
            x, y, w, h = track.bbox
            emotion = track.dominant_emotion
            conf = track.emotion_confidence

            identity_text = track.user_name if track.user_name else f"ID {track.track_id}"
            state_text = track.visual_state_label.replace("_", " ")
            emotion_mix = self._format_top_emotions(track.smoothed_probs, top_k=3)

            if track.quality >= 0.45:
                label = f"{identity_text} | {state_text}"
                detail = emotion_mix
            else:
                label = f"{identity_text} | low-quality face"
                detail = "expression unclear"

            color = self._emotion_color(emotion, conf)

            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

            label_y = max(22, y - 12)
            cv2.putText(
                out,
                label,
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
                cv2.LINE_AA,
            )

            detail_y = min(label_y + 22, out.shape[0] - 35)
            cv2.putText(
                out,
                detail,
                (x, detail_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
                cv2.LINE_AA,
            )

            advice_y = min(y + h + 25, out.shape[0] - 10)
            cv2.putText(
                out,
                track.visual_state_advice,
                (x, advice_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
                cv2.LINE_AA,
            )

        return out

    def _emotion_color(self, emotion: str, conf: float) -> Tuple[int, int, int]:
        if conf < self.display_min_confidence:
            return (180, 180, 180)
        if emotion == "joy":
            return (0, 255, 0)
        if emotion == "sadness":
            return (255, 0, 0)
        if emotion == "anger":
            return (0, 0, 255)
        if emotion == "fear":
            return (255, 0, 255)
        if emotion == "surprise":
            return (0, 255, 255)
        return (200, 200, 0)

    def _bbox_center(self, bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        x, y, w, h = bbox
        return (x + w // 2, y + h // 2)

    def _euclidean(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def _empty_output(self, frame: Optional[np.ndarray] = None) -> VideoPerceptionOutput:
        annotated = None
        if isinstance(frame, np.ndarray) and frame.size > 0:
            annotated = frame.copy()
            cv2.putText(
                annotated,
                "No face detected",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return VideoPerceptionOutput(
            emotion_probs=self._neutral_probs(),
            confidence=0.0,
            quality=0.0,
            source="video",
            annotated_frame=annotated,
            face_tracks=[],
            primary_face_id=None,
            primary_bbox=None,
        )
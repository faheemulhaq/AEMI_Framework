from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    user_id: Optional[str]
    score: float
    reason: str
    best_score: float = 0.0
    second_best_score: float = 0.0


class FaceIdentityManager:
    """
    Lightweight face re-identification for AEMI.

    This is NOT a production biometric authentication system.
    It is a practical project-level persistent identity layer.

    Stronger version:
    - stricter face quality gate
    - duplicate template suppression
    - top-k user scoring instead of single lucky template
    - second-best margin validation
    - safer thresholds for multi-user demo situations
    """

    def __init__(
        self,
        conn,
        face_size: Tuple[int, int] = (96, 96),
        match_threshold: float = 0.92,
        min_margin: float = 0.035,
        max_templates_per_user: int = 12,
        min_quality_for_enroll: float = 0.30,
        min_quality_for_match: float = 0.28,
        duplicate_template_threshold: float = 0.985,
        user_top_k: int = 3,
    ):
        self.conn = conn
        self.face_size = tuple(face_size)
        self.match_threshold = float(match_threshold)
        self.min_margin = float(min_margin)
        self.max_templates_per_user = int(max_templates_per_user)
        self.min_quality_for_enroll = float(min_quality_for_enroll)
        self.min_quality_for_match = float(min_quality_for_match)
        self.duplicate_template_threshold = float(duplicate_template_threshold)
        self.user_top_k = int(max(1, user_top_k))

        self._init_table()

    # ------------------------------------------------------------------
    # DB
    # ------------------------------------------------------------------

    def _init_table(self) -> None:
        cur = self.conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS face_identity(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            descriptor TEXT NOT NULL,
            quality REAL DEFAULT 0.0,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_face_identity_user_id ON face_identity(user_id)")
        self.conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enroll_user_from_crop(self, user_id: str, face_crop: np.ndarray) -> bool:
        descriptor, quality = self._build_descriptor(face_crop)
        if descriptor is None:
            return False

        if quality < self.min_quality_for_enroll:
            return False

        if self._is_duplicate_for_user(user_id, descriptor):
            return False

        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO face_identity(user_id, descriptor, quality)
            VALUES (?, ?, ?)
            """,
            (user_id, json.dumps(descriptor.tolist()), float(quality))
        )
        self.conn.commit()

        self._trim_user_templates(user_id)
        return True

    def enroll_user_multi(self, user_id: str, face_crops: List[np.ndarray]) -> int:
        saved = 0
        for crop in face_crops:
            if self.enroll_user_from_crop(user_id, crop):
                saved += 1
        return saved

    def match_face(self, face_crop: np.ndarray) -> MatchResult:
        probe, probe_quality = self._build_descriptor(face_crop)
        if probe is None:
            return MatchResult(
                matched=False,
                user_id=None,
                score=0.0,
                reason="invalid_face_crop",
                best_score=0.0,
                second_best_score=0.0,
            )

        if probe_quality < self.min_quality_for_match:
            return MatchResult(
                matched=False,
                user_id=None,
                score=0.0,
                reason="low_probe_quality",
                best_score=0.0,
                second_best_score=0.0,
            )

        templates = self._load_all_templates()
        if not templates:
            return MatchResult(
                matched=False,
                user_id=None,
                score=0.0,
                reason="no_enrolled_users",
                best_score=0.0,
                second_best_score=0.0,
            )

        user_scores: Dict[str, List[float]] = {}

        for user_id, desc, quality in templates:
            if quality < self.min_quality_for_match:
                continue

            score = self._cosine_similarity(probe, desc)
            if score < 0:
                continue

            user_scores.setdefault(user_id, []).append(score)

        if not user_scores:
            return MatchResult(
                matched=False,
                user_id=None,
                score=0.0,
                reason="no_valid_templates",
                best_score=0.0,
                second_best_score=0.0,
            )

        aggregated: List[Tuple[str, float]] = []
        for user_id, scores in user_scores.items():
            scores_sorted = sorted(scores, reverse=True)
            top_scores = scores_sorted[: self.user_top_k]
            agg_score = float(sum(top_scores) / len(top_scores))
            aggregated.append((user_id, agg_score))

        aggregated.sort(key=lambda x: x[1], reverse=True)

        best_user_id, best_score = aggregated[0]
        second_best_score = aggregated[1][1] if len(aggregated) > 1 else 0.0
        margin = best_score - second_best_score

        if best_score < self.match_threshold:
            return MatchResult(
                matched=False,
                user_id=None,
                score=float(best_score),
                reason="below_threshold",
                best_score=float(best_score),
                second_best_score=float(second_best_score),
            )

        if len(aggregated) > 1 and margin < self.min_margin:
            return MatchResult(
                matched=False,
                user_id=None,
                score=float(best_score),
                reason="ambiguous_match",
                best_score=float(best_score),
                second_best_score=float(second_best_score),
            )

        return MatchResult(
            matched=True,
            user_id=best_user_id,
            score=float(best_score),
            reason="matched",
            best_score=float(best_score),
            second_best_score=float(second_best_score),
        )

    def get_user_template_count(self, user_id: str) -> int:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) AS c FROM face_identity WHERE user_id = ?", (user_id,))
        row = cur.fetchone()
        return int(row["c"]) if row else 0

    def delete_user_templates(self, user_id: str) -> None:
        cur = self.conn.cursor()
        cur.execute("DELETE FROM face_identity WHERE user_id = ?", (user_id,))
        self.conn.commit()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _trim_user_templates(self, user_id: str) -> None:
        cur = self.conn.cursor()
        cur.execute("""
        SELECT id
        FROM face_identity
        WHERE user_id = ?
        ORDER BY quality DESC, id DESC
        """, (user_id,))
        rows = cur.fetchall()

        if len(rows) <= self.max_templates_per_user:
            return

        keep_ids = {row["id"] for row in rows[: self.max_templates_per_user]}
        delete_ids = [row["id"] for row in rows if row["id"] not in keep_ids]

        if delete_ids:
            cur.executemany("DELETE FROM face_identity WHERE id = ?", [(i,) for i in delete_ids])
            self.conn.commit()

    def _load_all_templates(self) -> List[Tuple[str, np.ndarray, float]]:
        cur = self.conn.cursor()
        cur.execute("SELECT user_id, descriptor, quality FROM face_identity")
        rows = cur.fetchall()

        out: List[Tuple[str, np.ndarray, float]] = []
        for row in rows:
            try:
                desc = np.asarray(json.loads(row["descriptor"]), dtype=np.float32)
                quality = float(row["quality"]) if row["quality"] is not None else 0.0
                if desc.ndim == 1 and desc.size > 0:
                    out.append((row["user_id"], desc, quality))
            except Exception:
                continue
        return out

    def _load_user_templates(self, user_id: str) -> List[np.ndarray]:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT descriptor FROM face_identity WHERE user_id = ? ORDER BY quality DESC, id DESC",
            (user_id,),
        )
        rows = cur.fetchall()

        templates: List[np.ndarray] = []
        for row in rows:
            try:
                desc = np.asarray(json.loads(row["descriptor"]), dtype=np.float32)
                if desc.ndim == 1 and desc.size > 0:
                    templates.append(desc)
            except Exception:
                continue
        return templates

    def _is_duplicate_for_user(self, user_id: str, descriptor: np.ndarray) -> bool:
        existing = self._load_user_templates(user_id)
        for old_desc in existing:
            sim = self._cosine_similarity(descriptor, old_desc)
            if sim >= self.duplicate_template_threshold:
                return True
        return False

    def _build_descriptor(self, face_crop: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        if face_crop is None or not isinstance(face_crop, np.ndarray) or face_crop.size == 0:
            return None, 0.0

        try:
            if face_crop.ndim == 3:
                gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_crop.copy()

            h, w = gray.shape[:2]
            if h < 45 or w < 45:
                return None, 0.0

            gray = cv2.equalizeHist(gray)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

            resized = cv2.resize(gray, self.face_size, interpolation=cv2.INTER_AREA)

            raw = resized.astype(np.float32) / 255.0
            raw = raw.flatten()

            hist = cv2.calcHist([resized], [0], None, [32], [0, 256]).flatten().astype(np.float32)
            hist_sum = float(hist.sum())
            if hist_sum > 0:
                hist /= hist_sum

            edges = cv2.Canny(resized, 60, 120)
            edge_small = cv2.resize(edges, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            edge_vec = edge_small.flatten()

            grad_x = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = cv2.magnitude(grad_x, grad_y)
            grad_small = cv2.resize(grad_mag, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
            grad_norm = float(np.max(grad_small))
            if grad_norm > 0:
                grad_small /= grad_norm
            grad_vec = grad_small.flatten()

            descriptor = np.concatenate([raw, hist, edge_vec, grad_vec]).astype(np.float32)

            norm = float(np.linalg.norm(descriptor))
            if norm <= 1e-8:
                return None, 0.0
            descriptor /= norm

            brightness = float(np.mean(resized))
            contrast = float(np.std(resized))
            sharpness = float(cv2.Laplacian(resized, cv2.CV_64F).var())
            edge_density = float(np.mean(edges > 0)) if edges.size > 0 else 0.0

            if 65 <= brightness <= 190:
                brightness_score = 1.0
            elif 45 <= brightness <= 215:
                brightness_score = 0.70
            else:
                brightness_score = 0.35

            contrast_score = float(np.clip(contrast / 45.0, 0.0, 1.0))
            sharpness_score = float(np.clip(sharpness / 140.0, 0.0, 1.0))
            edge_score = float(np.clip(edge_density / 0.18, 0.0, 1.0))

            quality = (
                0.25 * brightness_score
                + 0.25 * contrast_score
                + 0.30 * sharpness_score
                + 0.20 * edge_score
            )
            quality = float(np.clip(quality, 0.0, 1.0))

            if quality < 0.20:
                return None, quality

            return descriptor, quality

        except Exception:
            return None, 0.0

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None:
            return -1.0
        if a.shape != b.shape:
            return -1.0

        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return -1.0

        return float(np.dot(a, b) / denom)
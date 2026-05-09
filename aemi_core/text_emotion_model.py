from dataclasses import dataclass
from typing import Dict

try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


@dataclass
class PerceptionOutput:
    emotion_probs: Dict[str, float]
    confidence: float
    quality: float
    source: str


MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"


class TextEmotionModel:
    def __init__(self):
        self.use_fallback = not TORCH_AVAILABLE

        if not self.use_fallback:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
                self.model.eval()
                self.labels = self.model.config.id2label
            except Exception as e:
                print(f"Real text emotion model unavailable, using fallback. Reason: {e}")
                self.use_fallback = True

    def predict(self, text: str) -> PerceptionOutput:
        if self.use_fallback:
            return self._fallback_predict(text)
        return self._hf_predict(text)

    def _hf_predict(self, text: str) -> PerceptionOutput:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).squeeze()

        emotion_probs = {
            self.labels[i].lower(): float(probs[i])
            for i in range(len(probs))
        }

        confidence = float(torch.max(probs))

        # For text, quality can depend on input richness
        token_count = max(1, len(text.split()))
        quality = min(1.0, 0.3 + token_count / 20.0)

        return PerceptionOutput(
            emotion_probs=emotion_probs,
            confidence=confidence,
            quality=quality,
            source="text"
        )

    def _fallback_predict(self, text: str) -> PerceptionOutput:
        t = text.lower()

        emotion_probs = {
            "anger": 0.02,
            "disgust": 0.01,
            "fear": 0.02,
            "joy": 0.02,
            "neutral": 0.80,
            "sadness": 0.10,
            "surprise": 0.03,
        }

        if any(k in t for k in ["sad", "depressed", "down", "cry"]):
            emotion_probs.update({"sadness": 0.75, "neutral": 0.15, "joy": 0.01})
        elif any(k in t for k in ["happy", "great", "excited", "joy"]):
            emotion_probs.update({"joy": 0.80, "neutral": 0.12, "sadness": 0.01})
        elif any(k in t for k in ["stress", "worried", "anxious", "panic", "fear", "exam"]):
            emotion_probs.update({"fear": 0.65, "neutral": 0.20, "sadness": 0.08})
        elif any(k in t for k in ["angry", "mad", "frustrated"]):
            emotion_probs.update({"anger": 0.70, "neutral": 0.18, "sadness": 0.05})
        elif any(k in t for k in ["sleepy", "tired", "headache", "migraine", "exhausted"]):
            emotion_probs.update({"sadness": 0.35, "neutral": 0.45, "fear": 0.10})

        confidence = max(emotion_probs.values())
        quality = min(1.0, 0.3 + len(text.split()) / 20.0)

        return PerceptionOutput(
            emotion_probs=emotion_probs,
            confidence=confidence,
            quality=quality,
            source="text"
        )
try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

    class EmotionModel:
        def __init__(self):
            print("Loading emotion model...")
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
            self.model.eval()
            self.labels = self.model.config.id2label
            self.fallback = False

        def predict(self, text: str):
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
            return emotion_probs, confidence

except Exception as e:
    print("Torch/HF model unavailable, using fallback emotion model.")
    print(f"Reason: {e}")

    class EmotionModel:
        def __init__(self):
            self.fallback = True

        def predict(self, text: str):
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
            elif any(k in t for k in ["stress", "worried", "anxious", "panic", "fear"]):
                emotion_probs.update({"fear": 0.65, "neutral": 0.20, "sadness": 0.08})
            elif any(k in t for k in ["angry", "mad", "frustrated"]):
                emotion_probs.update({"anger": 0.70, "neutral": 0.18, "sadness": 0.05})
            elif any(k in t for k in ["sleepy", "tired", "headache", "migraine", "exhausted"]):
                emotion_probs.update({"sadness": 0.35, "neutral": 0.45, "fear": 0.10})

            confidence = max(emotion_probs.values())
            return emotion_probs, confidence
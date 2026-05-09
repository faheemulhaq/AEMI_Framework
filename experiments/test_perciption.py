import sys
from pathlib import Path

# Add parent directory to path so we can import aemi_core
sys.path.insert(0, str(Path(__file__).parent.parent))

from aemi_core.text_emotion_model import TextEmotionModel
from aemi_core.fusion import confidence_weighted_fusion

model = TextEmotionModel()

sample = "I feel really stressed and overwhelmed about exams."
text_out = model.predict(sample)



print("TEXT OUTPUT:")
print(text_out)

fusion = confidence_weighted_fusion([text_out])

print("\nFUSION OUTPUT:")
print(fusion.fused_emotions)
print("WEIGHTS:", fusion.modality_weights)
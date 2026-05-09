import sys
from pathlib import Path

# Add parent directory to path so we can import aemi_core
sys.path.insert(0, str(Path(__file__).parent.parent))


from aemi_core.interaction_planner import build_interaction_plan
from aemi_core.dialogue import DialogueContext

ctx = DialogueContext()

plan = build_interaction_plan(
    intent="advice",
    readiness=0.62,
    valence=-0.40,
    arousal=0.32,
    trend=-0.10,
    ctx=ctx
)

print(plan)
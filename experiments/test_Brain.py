import sys
from pathlib import Path

# Add parent directory to path so we can import aemi_core
sys.path.insert(0, str(Path(__file__).parent.parent))


from aemi_core.dialogue import DialogueContext
from aemi_core.interaction_planner import build_interaction_plan
from aemi_core.brain import make_brain_decision

ctx = DialogueContext()
ctx.slots["subject"] = "maths"
ctx.slots["topic"] = "fractions"

plan = build_interaction_plan(
    intent="advice",
    readiness=0.62,
    valence=-0.30,
    arousal=0.28,
    trend=-0.05,
    ctx=ctx
)

brain = make_brain_decision(
    user_text="How do I manage exam stress?",
    intent="advice",
    readiness=0.62,
    valence=-0.30,
    arousal=0.28,
    trend=-0.05,
    plan=plan,
    ctx=ctx,
    safety_risk="low",
    memory_summary=None
)

print(brain)
import sys
from pathlib import Path

# Add parent directory to path so we can import aemi_core
sys.path.insert(0, str(Path(__file__).parent.parent))



from aemi_core.interaction_planner import build_interaction_plan
from aemi_core.dynamic_response_generator import generate_dynamic_response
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

response = generate_dynamic_response(
    user_text="How do I manage exam stress?",
    plan=plan,
    ctx=ctx
)

print(plan)
print()
print(response)
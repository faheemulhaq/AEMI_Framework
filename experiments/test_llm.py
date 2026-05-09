from os import sys
from pathlib import Path

# Add parent directory to path so we can import aemi_core
sys.path.insert(0, str(Path(__file__).parent.parent))

from aemi_core.dialogue import DialogueContext
from aemi_core.interaction_planner import build_interaction_plan
from aemi_core.response_context_builder import build_response_context
from aemi_core.llm_response_generator import generate_llm_style_response

ctx = DialogueContext()
ctx.slots["subject"] = "maths"

plan = build_interaction_plan(
    intent="advice",
    readiness=0.52,
    valence=-0.45,
    arousal=0.40,
    trend=-0.10,
    ctx=ctx
)

rc = build_response_context(
    intent="advice",
    readiness=0.52,
    valence=-0.45,
    arousal=0.40,
    trend=-0.10,
    plan=plan,
    ctx=ctx
)

response = generate_llm_style_response(
    user_text="How do I manage exam stress?",
    response_context=rc,
    ctx=ctx
)

print(response)
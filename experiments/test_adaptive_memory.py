from aemi_core.adaptive_memory import AdaptiveMemory

mem = AdaptiveMemory()

mem.update_after_turn(
    user_id="u1",
    valence=-0.4,
    arousal=0.6,
    intent="advice",
    action="structured_guidance",
    tone="warm",
    style="step-by-step",
    reward=0.7,
    extra_context={"subject": "maths"}
)

mem.update_after_turn(
    user_id="u1",
    valence=-0.2,
    arousal=0.4,
    intent="advice",
    action="structured_guidance",
    tone="warm",
    style="step-by-step",
    reward=0.8
)

print(mem.summarize_for_brain("u1"))
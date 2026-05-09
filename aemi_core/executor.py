from dataclasses import dataclass
from typing import Optional
from .dialogue import DialogueContext
from .tools import generate_practice_questions

@dataclass
class ExecResult:
    text: str
    followup_question: Optional[str] = None

def execute_action(action: str, ctx: DialogueContext) -> ExecResult:
    if action == "generate_questions":
        subject = ctx.slots.get("subject", "the subject")
        topic = ctx.slots.get("topic", "the topic")

        questions = generate_practice_questions(subject, topic)
        q_text = "\n".join([f"{i+1}) {q}" for i, q in enumerate(questions)])

        return ExecResult(
            text=f"Here are 5 practice questions for {subject} → {topic}:\n\n{q_text}",
            followup_question="Do you want step-by-step solutions, or a harder set?"
        )

    return ExecResult(
        text="I’m ready to continue.",
        followup_question="What would you like next?"
    )
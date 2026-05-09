from dataclasses import dataclass


@dataclass
class ReflectionResult:
    outcome: str
    reward: float
    rationale: str


class MetaReflection:
    """
    Evaluates whether the system's last action improved the user's emotional state.
    Produces a simple reward signal for adaptive learning.
    """

    def evaluate_turn(self, prev_valence, prev_arousal, curr_valence, curr_arousal):

        # emotional improvement
        if curr_valence > prev_valence and curr_arousal < prev_arousal:
            return ReflectionResult(
                outcome="improved",
                reward=1.0,
                rationale="User emotional state improved (valence up, arousal down)."
            )

        # emotional worsening
        if curr_valence < prev_valence and curr_arousal > prev_arousal:
            return ReflectionResult(
                outcome="worsened",
                reward=-1.0,
                rationale="User emotional state worsened (valence down, arousal up)."
            )

        # mild improvement
        if curr_valence > prev_valence:
            return ReflectionResult(
                outcome="slightly_improved",
                reward=0.5,
                rationale="User emotional state slightly improved."
            )

        # mild worsening
        if curr_valence < prev_valence:
            return ReflectionResult(
                outcome="slightly_worsened",
                reward=-0.5,
                rationale="User emotional state slightly worsened."
            )

        # neutral
        return ReflectionResult(
            outcome="neutral",
            reward=0.0,
            rationale="No significant emotional change detected."
        )
    
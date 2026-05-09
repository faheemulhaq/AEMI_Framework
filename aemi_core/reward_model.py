def clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def compute_turn_reward(
    *,
    prev_valence: float,
    prev_arousal: float,
    current_valence: float,
    current_arousal: float,
    user_replied: bool = True,
) -> float:
    valence_gain = current_valence - prev_valence

    overload_penalty = 0.0
    if prev_arousal > 0.7 and current_arousal > prev_arousal:
        overload_penalty = current_arousal - prev_arousal

    engagement_bonus = 0.10 if user_replied else 0.0

    reward = (
        0.60 * valence_gain
        - 0.40 * overload_penalty
        + engagement_bonus
    )
    return clip(reward)
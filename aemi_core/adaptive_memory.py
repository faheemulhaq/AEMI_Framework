from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


@dataclass
class UserPreferenceProfile:
    preferred_tone: Optional[str] = None
    preferred_style: Optional[str] = None
    preferred_action_types: Dict[str, int] = field(default_factory=dict)
    support_history: Dict[str, int] = field(default_factory=dict)


@dataclass
class EmotionalPatternMemory:
    recent_valence: List[float] = field(default_factory=list)
    recent_arousal: List[float] = field(default_factory=list)
    recent_intents: List[str] = field(default_factory=list)
    recent_actions: List[str] = field(default_factory=list)


@dataclass
class AdaptiveMemoryState:
    user_id: str
    preference_profile: UserPreferenceProfile = field(default_factory=UserPreferenceProfile)
    emotional_patterns: EmotionalPatternMemory = field(default_factory=EmotionalPatternMemory)
    action_effectiveness: Dict[str, List[float]] = field(default_factory=dict)
    important_context: Dict[str, Any] = field(default_factory=dict)


class AdaptiveMemory:
    def __init__(self):
        self.user_store: Dict[str, AdaptiveMemoryState] = {}

    def get_or_create_user(self, user_id: str = "default_user") -> AdaptiveMemoryState:
        if user_id not in self.user_store:
            self.user_store[user_id] = AdaptiveMemoryState(user_id=user_id)
        return self.user_store[user_id]

    def update_after_turn(
        self,
        user_id: str,
        valence: float,
        arousal: float,
        intent: str,
        action: str,
        tone: Optional[str] = None,
        style: Optional[str] = None,
        reward: Optional[float] = None,
        extra_context: Optional[Dict[str, Any]] = None
    ) -> None:
        mem = self.get_or_create_user(user_id)

        mem.emotional_patterns.recent_valence.append(valence)
        mem.emotional_patterns.recent_arousal.append(arousal)
        mem.emotional_patterns.recent_intents.append(intent)
        mem.emotional_patterns.recent_actions.append(action)

        # keep only recent history
        mem.emotional_patterns.recent_valence = mem.emotional_patterns.recent_valence[-20:]
        mem.emotional_patterns.recent_arousal = mem.emotional_patterns.recent_arousal[-20:]
        mem.emotional_patterns.recent_intents = mem.emotional_patterns.recent_intents[-20:]
        mem.emotional_patterns.recent_actions = mem.emotional_patterns.recent_actions[-20:]

        if tone:
            mem.preference_profile.preferred_tone = tone
        if style:
            mem.preference_profile.preferred_style = style

        mem.preference_profile.preferred_action_types[action] = (
            mem.preference_profile.preferred_action_types.get(action, 0) + 1
        )
        mem.preference_profile.support_history[intent] = (
            mem.preference_profile.support_history.get(intent, 0) + 1
        )

        if reward is not None:
            if action not in mem.action_effectiveness:
                mem.action_effectiveness[action] = []
            mem.action_effectiveness[action].append(reward)
            mem.action_effectiveness[action] = mem.action_effectiveness[action][-20:]

        if extra_context:
            mem.important_context.update(extra_context)

    def summarize_for_brain(self, user_id: str = "default_user") -> Dict[str, Any]:
        mem = self.get_or_create_user(user_id)

        avg_valence = (
            sum(mem.emotional_patterns.recent_valence) / len(mem.emotional_patterns.recent_valence)
            if mem.emotional_patterns.recent_valence else 0.0
        )
        avg_arousal = (
            sum(mem.emotional_patterns.recent_arousal) / len(mem.emotional_patterns.recent_arousal)
            if mem.emotional_patterns.recent_arousal else 0.0
        )

        best_action = None
        best_action_score = None
        for action, rewards in mem.action_effectiveness.items():
            if rewards:
                score = sum(rewards) / len(rewards)
                if best_action_score is None or score > best_action_score:
                    best_action_score = score
                    best_action = action

        return {
            "preferred_tone": mem.preference_profile.preferred_tone,
            "preferred_style": mem.preference_profile.preferred_style,
            "most_used_actions": mem.preference_profile.preferred_action_types,
            "support_history": mem.preference_profile.support_history,
            "avg_valence": avg_valence,
            "avg_arousal": avg_arousal,
            "best_action_so_far": best_action,
            "best_action_score": best_action_score,
            "important_context": mem.important_context,
        }
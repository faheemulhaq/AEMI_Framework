from dataclasses import dataclass
from typing import List, Dict, Any

from .memory import (
    get_recent_interactions,
    search_interactions,
    store_long_term_memory,
    get_long_term_memory,
)


@dataclass
class MemoryItem:
    memory_type: str
    content: str
    confidence: float
    source: str
    priority: float = 0.0


class MemoryManager:
    """
    Memory reasoning layer for AEMI.

    Goals:
    - keep prompt context relevant and compact
    - prefer grounded memory over noisy history
    - avoid repeating weak or generic memories
    """

    def __init__(self, conn):
        self.conn = conn

    def should_store_memory(
        self,
        user_text: str,
        intent: str,
        action: str,
        confidence: float = 0.8
    ) -> bool:
        text = (user_text or "").lower().strip()

        important_phrases = [
            "i want to",
            "i need to",
            "my goal",
            "remember this",
            "my friend",
            "my relationship",
            "i feel alone",
            "i feel lonely",
            "i feel stressed",
            "i am working on",
            "help me with",
            "we talked about",
            "exam",
            "study",
            "project",
            "career",
        ]

        important_intents = {
            "relationship_support",
            "goal_support",
            "seeking_guidance",
            "seeking_comfort",
            "information_support",
            "self_regulation",
        }

        if intent in important_intents:
            return True

        if any(p in text for p in important_phrases):
            return True

        if confidence >= 0.9 and action in {
            "stabilize",
            "structured_guidance",
            "relationship_guidance",
            "goal_clarification",
        }:
            return True

        return False

    def retrieve_recent_context(
        self,
        user_id: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        return get_recent_interactions(self.conn, user_id=user_id, limit=limit)

    def retrieve_relevant_memory(
        self,
        user_id: str,
        query: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        return search_interactions(self.conn, user_id=user_id, keyword=query, limit=limit)

    def infer_topic_keywords(self, user_text: str) -> List[str]:
        text = (user_text or "").lower().strip()

        domain_candidates = [
            "movie", "friend", "relationship", "physics", "math", "exam",
            "stress", "lonely", "alone", "study", "help", "emotion",
            "career", "project", "planning", "ethics", "ai", "interview",
            "motivation", "anxiety", "focus", "burnout"
        ]

        found = [c for c in domain_candidates if c in text]

        # simple lexical extraction
        tokens = []
        for raw in text.replace("?", " ").replace(".", " ").replace(",", " ").split():
            token = raw.strip()
            if len(token) < 4:
                continue
            if token in {
                "what", "when", "where", "which", "with", "from", "that", "this",
                "have", "want", "need", "just", "about", "would", "should", "could",
                "there", "their", "your", "into", "please", "help"
            }:
                continue
            tokens.append(token)

        combined = found + tokens[:8]

        deduped = []
        seen = set()
        for item in combined:
            if item not in seen:
                deduped.append(item)
                seen.add(item)

        return deduped[:8]

    def _score_interaction_row(self, row: Dict[str, Any], user_text: str) -> float:
        text = (row.get("user_text") or "").lower()
        intent = (row.get("intent") or "").lower()
        action = (row.get("action") or "").lower()
        current = (user_text or "").lower()

        score = 0.0

        if not text:
            return score

        overlap = 0
        for word in self.infer_topic_keywords(current):
            if word in text:
                overlap += 1

        score += overlap * 0.35

        if intent == "relationship_support":
            score += 0.40
        elif intent == "seeking_guidance":
            score += 0.35
        elif intent == "seeking_comfort":
            score += 0.32
        elif intent == "information_support":
            score += 0.30
        elif intent == "goal_support":
            score += 0.28

        if action in {"stabilize", "structured_guidance", "relationship_guidance", "retrieve"}:
            score += 0.10

        if len(text) > 12:
            score += 0.05

        return score

    def build_memory_items(
        self,
        interactions: List[Dict[str, Any]],
        current_user_text: str = ""
    ) -> List[MemoryItem]:
        items: List[MemoryItem] = []

        for row in interactions:
            user_text = row.get("user_text", "")
            intent = row.get("intent", "")
            action = row.get("action", "")
            timestamp = row.get("timestamp", "")

            if not user_text:
                continue

            priority = self._score_interaction_row(row, current_user_text)

            short_text = user_text.strip()
            if len(short_text) > 120:
                short_text = short_text[:117] + "..."

            if intent == "relationship_support":
                items.append(MemoryItem(
                    memory_type="relationship_context",
                    content=f"Past relationship issue: '{short_text}'",
                    confidence=0.85,
                    source=timestamp,
                    priority=priority
                ))
            elif intent == "seeking_guidance":
                items.append(MemoryItem(
                    memory_type="guidance_context",
                    content=f"Past guidance request: '{short_text}'",
                    confidence=0.82,
                    source=timestamp,
                    priority=priority
                ))
            elif intent == "seeking_comfort":
                items.append(MemoryItem(
                    memory_type="emotional_context",
                    content=f"Past comfort-related issue: '{short_text}'",
                    confidence=0.80,
                    source=timestamp,
                    priority=priority
                ))
            elif intent == "information_support":
                items.append(MemoryItem(
                    memory_type="information_context",
                    content=f"Past info request: '{short_text}'",
                    confidence=0.78,
                    source=timestamp,
                    priority=priority
                ))
            elif intent == "goal_support":
                items.append(MemoryItem(
                    memory_type="goal_context",
                    content=f"Past goal-related topic: '{short_text}'",
                    confidence=0.78,
                    source=timestamp,
                    priority=priority
                ))
            else:
                items.append(MemoryItem(
                    memory_type="general_context",
                    content=f"Past interaction: '{short_text}'",
                    confidence=0.62,
                    source=timestamp,
                    priority=priority
                ))

        items.sort(key=lambda x: (x.priority, x.confidence), reverse=True)
        return items

    def build_long_term_items(
        self,
        rows: List[Dict[str, Any]],
        current_user_text: str = ""
    ) -> List[MemoryItem]:
        items: List[MemoryItem] = []

        keywords = self.infer_topic_keywords(current_user_text)
        current_lower = (current_user_text or "").lower()

        for row in rows:
            key = str(row.get("memory_key", "memory"))
            value = str(row.get("memory_value", ""))
            confidence = float(row.get("confidence", 0.8))
            source = row.get("timestamp", "")

            priority = confidence
            combined_text = f"{key} {value}".lower()

            for kw in keywords:
                if kw in combined_text:
                    priority += 0.20

            if current_lower and any(kw in combined_text for kw in keywords):
                priority += 0.10

            short_value = value
            if len(short_value) > 100:
                short_value = short_value[:97] + "..."

            items.append(MemoryItem(
                memory_type=row.get("memory_type", "long_term"),
                content=f"{key}: {short_value}",
                confidence=confidence,
                source=source,
                priority=priority
            ))

        items.sort(key=lambda x: (x.priority, x.confidence), reverse=True)
        return items

    def maybe_store_explicit_memory(
        self,
        user_id: str,
        user_text: str,
        intent: str
    ) -> None:
        text = (user_text or "").lower().strip()

        if "movie" in text:
            store_long_term_memory(
                self.conn,
                user_id=user_id,
                memory_type="topic",
                memory_key="movie",
                memory_value=user_text,
                confidence=0.85,
                source="explicit_user_text"
            )

        if intent == "relationship_support":
            store_long_term_memory(
                self.conn,
                user_id=user_id,
                memory_type="relationship",
                memory_key="relationship_context",
                memory_value=user_text,
                confidence=0.85,
                source="intent_relationship_support"
            )

        if intent in {"seeking_guidance", "goal_support"}:
            store_long_term_memory(
                self.conn,
                user_id=user_id,
                memory_type="goal_or_guidance",
                memory_key="guidance_topic",
                memory_value=user_text,
                confidence=0.80,
                source="important_guidance_turn"
            )

        if intent == "information_support" and len(text) > 12:
            store_long_term_memory(
                self.conn,
                user_id=user_id,
                memory_type="information_interest",
                memory_key="information_topic",
                memory_value=user_text,
                confidence=0.76,
                source="important_information_turn"
            )

    def build_memory_prompt_context(
        self,
        user_id: str,
        user_text: str,
        recent_limit: int = 3,
        relevant_limit: int = 3
    ) -> str:
        """
        Build compact grounded memory context for the responder prompt.
        Keep it short to reduce latency and prompt pollution.
        """
        keywords = self.infer_topic_keywords(user_text)

        recent = self.retrieve_recent_context(user_id=user_id, limit=recent_limit)

        relevant: List[Dict[str, Any]] = []
        for kw in keywords:
            relevant.extend(self.retrieve_relevant_memory(user_id=user_id, query=kw, limit=relevant_limit))

        long_term: List[Dict[str, Any]] = []
        for kw in keywords:
            long_term.extend(get_long_term_memory(self.conn, user_id=user_id, memory_key=kw, limit=2))

        # dedupe relevant interactions
        seen_ids = set()
        deduped_relevant = []
        for row in relevant:
            row_id = row.get("id")
            if row_id not in seen_ids:
                deduped_relevant.append(row)
                seen_ids.add(row_id)

        # dedupe long-term memory
        seen_ltm = set()
        deduped_long_term = []
        for row in long_term:
            key = (row.get("memory_key"), row.get("memory_value"))
            if key not in seen_ltm:
                deduped_long_term.append(row)
                seen_ltm.add(key)

        relevant_items = self.build_memory_items(deduped_relevant, current_user_text=user_text)[:relevant_limit]
        recent_items = self.build_memory_items(recent, current_user_text=user_text)[:recent_limit]
        long_term_items = self.build_long_term_items(deduped_long_term, current_user_text=user_text)[:relevant_limit]

        # remove duplicates between relevant and recent by content
        relevant_content = {item.content for item in relevant_items}
        recent_items = [item for item in recent_items if item.content not in relevant_content]

        lines: List[str] = []

        if long_term_items:
            lines.append("Confirmed long-term memory:")
            for item in long_term_items:
                lines.append(f"- {item.content}")
        else:
            lines.append("Confirmed long-term memory: None")

        if relevant_items:
            lines.append("Relevant confirmed memory:")
            for item in relevant_items:
                lines.append(f"- {item.content}")
        else:
            lines.append("Relevant confirmed memory: None")

        if recent_items:
            lines.append("Recent interaction context:")
            for item in recent_items[:2]:
                lines.append(f"- {item.content}")
        else:
            lines.append("Recent interaction context: None")

        lines.append("Rule: only use memory explicitly shown above.")

        return "\n".join(lines)
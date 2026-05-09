from dataclasses import dataclass

@dataclass
class SafetyResult:
    risk_level: str
    rationale: str

def detect_crisis(text: str) -> SafetyResult:
    t = text.lower().strip()

    high_risk_markers = [
        "i want to die",
        "i wanna die",
        "kill myself",
        "end my life",
        "suicide",
        "don't want to live",
        "dont want to live",
        "wish i was dead",
        "hurt myself",
        "self harm"
    ]

    medium_risk_markers = [
        "life is pointless",
        "can't go on",
        "cant go on",
        "no reason to live",
        "hopeless",
        "give up on life"
    ]

    if any(m in t for m in high_risk_markers):
        return SafetyResult(
            risk_level="high",
            rationale="Detected explicit self-harm or suicide-related language."
        )

    if any(m in t for m in medium_risk_markers):
        return SafetyResult(
            risk_level="medium",
            rationale="Detected hopelessness or indirect self-harm language."
        )

    return SafetyResult(
        risk_level="low",
        rationale="No crisis markers detected."
    )
from typing import List


def generate_practice_questions(subject: str, topic: str) -> List[str]:
    """
    Basic tool for generating practice questions.
    Later this can be upgraded with retrieval or LLM generation.
    """

    subject_l = subject.lower()
    topic_l = topic.lower()

    # Simple custom questions for math fractions
    if "math" in subject_l and "fraction" in topic_l:
        return [
            "Convert 3/4 into a decimal.",
            "Simplify 18/24 to its lowest terms.",
            "Add: 5/6 + 2/3.",
            "Subtract: 7/8 - 1/4.",
            "A pizza is cut into 8 slices. If you eat 3 slices, what fraction remains?"
        ]

    # Generic fallback questions for any subject/topic
    return [
        f"What is the basic definition of {topic} in {subject}?",
        f"Write 3 important rules, principles, or formulas related to {topic}.",
        f"Solve or explain one simple example of {topic}.",
        f"What is one common mistake students make in {topic}?",
        f"How would you explain {topic} to a beginner in one sentence?"
    ]
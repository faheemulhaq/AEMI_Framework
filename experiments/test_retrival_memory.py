

import os
import sys
from pathlib import Path
# Add parent directory to path so we can import aemi_core
sys.path.insert(0, str(Path(__file__).parent.parent))

from aemi_core.retrieval_manager import build_retrieval_decision

cases = [
    ("what is reinforcement learning", "information_support", "information_support", 0.8, None),
    ("i want to talk to her after hurting her", "relationship_support", "relationship_support", 0.7, None),
    ("how do i study fractions better", "seeking_guidance", "practical_guidance", 0.7, "study_support"),
    ("i feel overwhelmed and want to relax", "self_regulation", "emotional_regulation", 0.7, None),
]

for c in cases:
    print(build_retrieval_decision(*c))
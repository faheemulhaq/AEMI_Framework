import sys
from pathlib import Path

from aemi_core.state_encoder import get_state_dim
print(get_state_dim())

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aemi_core.ppo_policy_wrapper import PPOPolicyWrapper

ppo = PPOPolicyWrapper(model_path="artifacts/ppo/aemi_ppo.zip", enabled=True)
print("PPO Available:", ppo.available)
print(ppo.get_runtime_stats())
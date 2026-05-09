from pathlib import Path
from dotenv import load_dotenv
import os

from huggingface_hub import InferenceClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

token = os.getenv("HF_TOKEN")
print("token loaded:", bool(token))
print("token prefix:", token[:8])
print("token suffix:", token[-6:])

client = InferenceClient(token=token, timeout=20)

resp = client.chat_completion(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
    max_tokens=30,
)
print(resp)
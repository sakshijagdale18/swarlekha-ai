import os
import httpx
from dotenv import load_dotenv

load_dotenv()
base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
key = os.getenv("LLM_API_KEY", "")
print("Base URL:", base)
print("Model in use:", os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"))

r = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
print("Status:", r.status_code)
if r.status_code == 200:
    for m in r.json()["data"]:
        print(" -", m["id"])
else:
    print(r.text[:300])
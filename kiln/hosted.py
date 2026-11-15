"""Optional hosted LLM calls, cached to disk, with a local fallback.

If XAI_API_KEY is set, calls go to xAI's OpenAI-compatible endpoint. Otherwise they go to a local
ollama server, so every number in the book can be reproduced without an account. The key is read
from the environment only and is never written anywhere.
"""
import hashlib, json, os, pathlib, urllib.request

# [listing: backend]
def backend(local_model="qwen2.5:3b-instruct"):
    if os.environ.get("XAI_API_KEY"):
        return {"url": "https://api.x.ai/v1/chat/completions", "model": "grok-4.20-0309-non-reasoning",
                "key": os.environ["XAI_API_KEY"]}
    return {"url": "http://localhost:11434/v1/chat/completions", "model": local_model, "key": "ollama"}
# [/listing]

def chat(messages, be, cache_path, max_tokens=200):
    cache_path = pathlib.Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    k = hashlib.sha256(json.dumps([be["model"], messages]).encode()).hexdigest()[:16]
    if k not in cache:
        body = json.dumps({"model": be["model"], "messages": messages, "temperature": 0,
                           "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(be["url"], body, {"Content-Type": "application/json",
                                                       "Authorization": f"Bearer {be['key']}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            cache[k] = json.loads(r.read())["choices"][0]["message"]["content"]
        cache_path.write_text(json.dumps(cache, indent=0))
    return cache[k]

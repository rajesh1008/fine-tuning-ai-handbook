"""A teacher model behind a disk cache. Reads ANTHROPIC_API_KEY from the environment; never stores it.

Every completion is cached by (model, system, prompt, temperature, max_tokens, sample index), so a lab
re-runs offline and gives identical numbers once the cache exists. Token usage is recorded per call."""
import hashlib, json, os, threading
from concurrent.futures import ThreadPoolExecutor
from kiln import ROOT
PRICE = {"claude-haiku-4-5-20251001": (1.0, 5.0)}          # USD per million input, output tokens

class Teacher:
    # [listing: teacher]
    def __init__(self, model="claude-haiku-4-5-20251001", cache=ROOT / "ch10" / "cache" / "teacher.jsonl", workers=8):
        self.model, self.cache_path, self.workers, self.lock = model, cache, workers, threading.Lock()
        self.cache = {}
        if cache.exists():
            for l in open(cache): r = json.loads(l); self.cache[r["key"]] = r
        self.client = None

    def complete(self, prompt, system="", max_tokens=400, n=0):
        """n distinguishes repeated samples of the same prompt; sampling uses the provider default."""
        key = hashlib.sha256(json.dumps([self.model, system, prompt, max_tokens, n]).encode()).hexdigest()
        if key not in self.cache:
            if self.client is None:
                import anthropic; self.client = anthropic.Anthropic()      # key read from the environment
            msg = self.client.messages.create(model=self.model, system=system or "You are a careful assistant.",
                                              max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
            r = {"key": key, "text": msg.content[0].text, "in": msg.usage.input_tokens, "out": msg.usage.output_tokens}
            with self.lock:
                self.cache[key] = r
                with open(self.cache_path, "a") as f: f.write(json.dumps(r) + "\n")
        return self.cache[key]
    # [/listing]

    def batch(self, prompts, **kw):
        """prompts: list of str or (str, n). Runs uncached calls in parallel threads."""
        args = [(p, 0) if isinstance(p, str) else p for p in prompts]
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda a: self.complete(a[0], n=a[1], **kw), args))

    def cost(self, rows):
        pi, po = PRICE[self.model]
        tin, tout = sum(r["in"] for r in rows), sum(r["out"] for r in rows)
        return tin, tout, (tin * pi + tout * po) / 1e6

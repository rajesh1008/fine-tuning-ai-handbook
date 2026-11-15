"""A hosted pairwise judge behind the same interface as PairwiseJudge, plus a factory with a local fallback.

The hosted judge calls an OpenAI-compatible chat endpoint (xAI's by default) and asks for one letter.
The API key is read from the environment (XAI_API_KEY) at call time and never stored, logged or cached.
Every answer is cached by (judge, rubric, message, first reply, second reply), with the raw letter and
the provider's reported cost, so a lab replays offline and a reader without a key gets the same numbers.
When the key is unset and a judgement is not in the cache, make_judge() returns a local judge instead."""
import hashlib, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from .pairwise import PairwiseJudge, judge_prompt

BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
TICKS_PER_USD = 1e10            # xAI reports usage.cost_in_usd_ticks; one tick is 1e-10 USD

class HostedJudge(PairwiseJudge):
    # [listing: hosted]
    def __init__(self, model, name, cache_path, key_env="XAI_API_KEY", workers=6):
        self.model, self.name, self.path, self.key_env = model, name, cache_path, key_env
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        self.lock, self.workers, self.new = threading.RLock(), workers, 0
    def p_first(self, rubric, message, first, second):
        """1.0 if the judge answers A, 0.0 for B, 0.5 if it answers neither (no logprobs are exposed)."""
        key = self._key(rubric, message, first, second)
        if key not in self.cache:
            text, ticks = self._ask(judge_prompt(rubric, message, first, second))
            letter = text.strip().lstrip("*\"'( ").upper()[:1]
            with self.lock:
                self.cache[key] = {"p": {"A": 1.0, "B": 0.0}.get(letter, 0.5), "text": text, "ticks": ticks}
                self.new += 1
                if self.new % 10 == 0: self.save()
        return self.cache[key]["p"]
    # [/listing]

    def _ask(self, prompt, tries=5):
        key = os.environ.get(self.key_env)
        if not key: raise RuntimeError(f"{self.key_env} is not set and this judgement is not cached")
        body = {"model": self.model, "temperature": 0, "max_tokens": 4,
                "messages": [{"role": "user", "content": prompt}]}
        for t in range(tries):
            try:
                req = urllib.request.Request(BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                r = json.loads(urllib.request.urlopen(req, timeout=60).read())
                return r["choices"][0]["message"]["content"] or "", r.get("usage", {}).get("cost_in_usd_ticks", 0)
            except Exception as e:                       # rate limit or network: back off and retry
                if t == tries - 1: raise RuntimeError(f"hosted judge call failed: {type(e).__name__}") from None
                time.sleep(2 ** t)

    def prefill(self, rubric, triples, bs=None):
        """Fill the cache for many (message, first, second) triples with parallel requests."""
        todo = [t for t in triples if self._key(rubric, *t) not in self.cache]
        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(lambda t: self.p_first(rubric, *t), todo))
        self.save()

    def covers(self, rubric, triples):
        return all(self._key(rubric, *t) in self.cache for t in triples)

    def cost_usd(self):
        return sum(v.get("ticks", 0) for v in self.cache.values()) / TICKS_PER_USD

    def save(self):
        with self.lock: self.path.write_text(json.dumps(self.cache, indent=0))

# [listing: factory]
def make_judge(hosted, local, needed=()):
    """Use the hosted judge if a key is set or every needed judgement is already cached;
    otherwise build the local judge. hosted: (model, name, cache_path); local: a zero-argument factory."""
    J = HostedJudge(*hosted)
    if os.environ.get(J.key_env) or all(J.covers(r, ts) for r, ts in needed):
        return J
    print(f"{J.key_env} not set: using the local judge instead of {J.name}")
    return local()
# [/listing]

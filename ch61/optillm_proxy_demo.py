"""A teaching inference proxy in front of Juno Dose. OptiLLM is not installed on this box."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *
from ch61.best_of_n import pick_verifier, pick_self_consistency, pick_length


# [listing: proxy-route]
class TeachingProxy:
    """Route a request through a named test-time strategy, then call the local specialist.

    This is an OptiLLM-shaped front door, not OptiLLM. The installed-package probe
    is recorded in OUTPUT.txt; it is False on this box.
    """

    def __init__(self, model, strategy="none", n=4, temperature=TEMPERATURE):
        self.model = model
        self.strategy = strategy
        self.n = n
        self.temperature = temperature

    def complete(self, row):
        if self.strategy == "none":
            replies, _, _ = generate_replies(self.model, [row["prompt"]], max_new=MAX_NEW, temperature=0.0)
            return replies[0], {"strategy": "none", "n": 1}
        replies, _, _ = generate_replies(self.model, [row["prompt"]] * self.n,
                                         max_new=MAX_NEW, temperature=self.temperature)
        cands = []
        for text in replies:
            reward, info = verify_one(row, text)
            cands.append({
                "text": text, "reward": reward, "len": len(text.encode("utf-8")),
                "key": list(parse_key(row, text)),
            })
        if self.strategy == "bon_verifier":
            chosen = pick_verifier(cands)
        elif self.strategy == "self_consistency":
            chosen = pick_self_consistency(cands)
        elif self.strategy == "bon_length":
            chosen = pick_length(cands)
        else:
            raise ValueError(self.strategy)
        return chosen["text"], {"strategy": self.strategy, "n": self.n, "reward": chosen["reward"]}
# [/listing]


def main():
    def run(log):
        installed = bool(importlib.util.find_spec("optillm"))
        log(f"optillm_installed {installed}")
        seen, held, test = dose_splits()
        # A short, fixed slice so the demo is cheap and repeatable.
        rows = held[:8]
        model = load_wren(SFT_NAME)
        strategies = ("none", "bon_verifier", "self_consistency", "bon_length")
        torch_mod = __import__("torch")
        out = {"installed": installed, "n_rows": len(rows), "n": 4, "by_strategy": {}}
        for name in strategies:
            torch_mod.manual_seed(SEED + hash(name) % 1000)
            proxy = TeachingProxy(model, strategy=name, n=4, temperature=TEMPERATURE)
            rewards, texts = [], []
            t0 = __import__("time").perf_counter()
            cpu0 = cpu_seconds()
            for row in rows:
                text, meta = proxy.complete(row)
                r, _ = verify_one(row, text)
                rewards.append(r)
                texts.append(text[:120])
            wall = __import__("time").perf_counter() - t0
            cpu = cpu_seconds() - cpu0
            acc = round(sum(rewards) / len(rewards), 4)
            rec = {
                "accuracy": acc, "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
                "energy": energy_envelope(cpu), "sample": texts[0],
            }
            out["by_strategy"][name] = rec
            log(f"proxy {name}  n={4 if name!='none' else 1}  accuracy {acc}  "
                f"wall_s {rec['wall_s']} cpu_s {rec['cpu_s']} J_at_15W {rec['energy']['J_at_15W']}")
        drop(model)
        return out

    cached("proxy-demo", run)


if __name__ == "__main__":
    main()

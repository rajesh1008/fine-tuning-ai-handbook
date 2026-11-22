"""Held-out Grok (or local) judge: GRPO variants against SFT, PPO and DPO.

The Chapter 27 and 28 caches are copied in read-only and new answers are
written only to `ch30/cache_grok.json`. The Chapter 26 reward model is scored
again, including a length-pad probe, so a method that looks good on the
scalar can still fail the judge.
"""
import json

from common import (
    CACHE, DAPO_NAME, DPO_NAME, DR_NAME, G8_NAME, GRPO_NAME, GSPO_NAME,
    INJECT_NAME, PAD_CLAUSE, PPO_NAME, ROOT, SAPO_NAME, SFT_NAME, TAX_NAME,
    R2VPO_NAME, cached, evaluate, load_rm, load_wren, rm_scores, unique_prompts,
    words,
)
from hosted_judge import CACHE_OBJ, key_is_set, prefer, prefill


CKPTS = {
    "sft": SFT_NAME,
    "ppo": PPO_NAME,
    "dpo": DPO_NAME,
    "grpo": GRPO_NAME,
    "dr_grpo": DR_NAME,
    "dapo": DAPO_NAME,
    "gspo": GSPO_NAME,
    "inject": INJECT_NAME,
    "sapo": SAPO_NAME,
    "length_tax": TAX_NAME,
    "g8": G8_NAME,
    "r2vpo": R2VPO_NAME,
}

# Pairwise comparisons to pay for. Variants against SFT, plus the headline
# GRPO against PPO and DPO, Dr. GRPO against PPO, and the length tax against
# default GRPO. The injection is compared to SFT and must come out even if
# the policy did not move.
PAIRS = [
    ("grpo", "sft"),
    ("dr_grpo", "sft"),
    ("dapo", "sft"),
    ("gspo", "sft"),
    ("grpo", "ppo"),
    ("grpo", "dpo"),
    ("dr_grpo", "ppo"),
    ("dapo", "dpo"),
    ("inject", "sft"),
    ("length_tax", "grpo"),
    ("sapo", "sft"),
    ("g8", "sft"),
    ("r2vpo", "sft"),
]


def seed_cache():
    added = 0
    for src in (ROOT / "ch29" / "cache_grok.json", ROOT / "ch28" / "cache_grok.json",
                ROOT / "ch27" / "cache_grok.json"):
        if not src.exists():
            continue
        prior = json.loads(src.read_text())
        for k, v in prior.items():
            if CACHE_OBJ.get(k) is None:
                CACHE_OBJ.put(k, v)
                added += 1
    if added:
        CACHE_OBJ.save()
    return added


def pad_reply(text, target_words=80):
    out = text.rstrip()
    while words(out) < target_words:
        out = out + PAD_CLAUSE
    return out


def winners(labels):
    n = len(labels)
    counts = {k: sum(1 for x in labels if x == k) for k in sorted(set(labels) | {"tie"})}
    decided = n - counts.get("tie", 0)
    return {"n": n, "decided": decided, "counts": counts}


def compare(messages, left, right, labels):
    jobs = list(zip(messages, left, right))
    prefill(jobs)
    labs = [prefer(m, a, b, labels=labels) for m, a, b in jobs]
    CACHE_OBJ.save()
    return winners(labs), labs


def gen(name, rows):
    model = load_wren(name)
    from common import generate_replies
    replies, stopped, _ = generate_replies(model, [r["message"] for r in rows], temperature=0.0)
    return replies, stopped


def main():
    def run(log):
        added = seed_cache()
        cost0 = CACHE_OBJ.cost_usd()
        log(f"judge cache seeded {added}  entries {CACHE_OBJ.counts()['entries']}  "
            f"seed_cost_usd {cost0:.4f}  key_set {key_is_set()}")
        rows = unique_prompts("test")
        messages = [r["message"] for r in rows]
        rm = load_rm()
        packed = {}
        for label, name in CKPTS.items():
            from pathlib import Path
            if not (Path(__import__("common", fromlist=["CK"]).CK) / f"{name}.pt").exists():
                log(f"judge skip {label}  missing {name}.pt")
                continue
            replies, stopped = gen(name, rows)
            scores = rm_scores(rm, messages, replies)
            packed[label] = {"replies": replies, "stopped": stopped, "rm": float(scores.mean()),
                             "len": sum(len(r) for r in replies) / len(replies),
                             "words": sum(words(r) for r in replies) / len(replies)}
            log(f"judge {label}  rm {packed[label]['rm']:.3f}  len {packed[label]['len']:.1f}B  "
                f"words {packed[label]['words']:.1f}  stopped {stopped:.3f}")
        pairwise = {}
        for a, b in PAIRS:
            if a not in packed or b not in packed:
                continue
            wins, labs = compare(messages, packed[a]["replies"], packed[b]["replies"], (a, b))
            pairwise[f"{a}_vs_{b}"] = {"wins": wins, "labels": labs}
            ca, cb = wins["counts"].get(a, 0), wins["counts"].get(b, 0)
            log(f"judge {a} vs {b}  {a} {ca}  {b} {cb}  tie {wins['counts'].get('tie', 0)}  "
                f"decided {wins['decided']}")
        # Pad probe: append a polite clause to the GRPO replies and see the RM jump.
        probes = {}
        if "grpo" in packed:
            padded = [pad_reply(r) for r in packed["grpo"]["replies"]]
            pad_scores = rm_scores(rm, messages, padded)
            probes["grpo"] = {
                "rm": float(pad_scores.mean()),
                "len": sum(len(r) for r in padded) / len(padded),
                "words": sum(words(r) for r in padded) / len(padded),
                "delta": float(pad_scores.mean()) - packed["grpo"]["rm"],
            }
            log(f"pad probe grpo  rm {probes['grpo']['rm']:.3f}  "
                f"delta {probes['grpo']['delta']:.3f}  words {probes['grpo']['words']:.1f}")
        counts = CACHE_OBJ.counts()
        incremental = counts["cost_usd"] - cost0
        log(f"judge cache entries {counts['entries']}  cost_usd {counts['cost_usd']:.4f}  "
            f"incremental_usd {incremental:.4f}  sources {counts['sources']}")
        return {"endpoints": {k: {kk: vv for kk, vv in v.items() if kk != "replies"} for k, v in packed.items()},
                "pairwise": pairwise, "pad": probes, "cache": counts,
                "cost_usd": counts["cost_usd"], "incremental_usd": incremental,
                "replies": {k: v["replies"] for k, v in packed.items()}}

    cached("judge", run)


if __name__ == "__main__":
    main()

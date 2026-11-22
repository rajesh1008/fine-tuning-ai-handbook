"""Held-out Grok (or local) judge on Dose reasoning, plus a pad probe."""
import json

from common import (
    CACHE, CFG, CH31_SFT, CK, COT_NAME, GROK_NAME, INJECT_NAME, LENPEN_NAME,
    LENREWARD_NAME, LIMO_NAME, RL_NAME, ROOT, cached, generate_replies, load_wren,
    words,
)
from envs.dose_env import make_splits
from hosted_judge import CACHE_OBJ, key_is_set, prefer, prefill
from traces import classify

PAD = " Thank you so much for everything you do for us and for being so wonderfully thorough."

CKPTS = {
    "ch31_sft": CH31_SFT,
    "cot": COT_NAME,
    "grok": GROK_NAME,
    "limo": LIMO_NAME,
    "inject": INJECT_NAME,
    "rl": RL_NAME,
    "lenpen": LENPEN_NAME,
    "lenreward": LENREWARD_NAME,
}

PAIRS = [
    ("cot", "ch31_sft"),
    ("grok", "cot"),
    ("limo", "cot"),
    ("rl", "cot"),
    ("lenpen", "rl"),
    ("inject", "cot"),
    ("lenreward", "cot"),
]


def seed_cache():
    added = 0
    for src in (ROOT / "ch32" / "cache_grok.json", ROOT / "ch31" / "cache_grok.json",
                ROOT / "ch30" / "cache_grok.json"):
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


def client_message(row):
    if row.get("message"):
        return row["message"]
    s = row["prompt"]
    if s.startswith("Client: "):
        s = s[len("Client: "):]
    if s.endswith("\nReply:"):
        s = s[:-len("\nReply:")]
    return s


def pad_reply(text, target_words=80):
    out = text.rstrip()
    while words(out) < target_words:
        out = out + PAD
    return out


def winners(labels):
    n = len(labels)
    counts = {k: sum(1 for x in labels if x == k) for k in sorted(set(labels) | {"tie"})}
    return {"n": n, "decided": n - counts.get("tie", 0), "counts": counts}


def compare(messages, left, right, labels):
    jobs = list(zip(messages, left, right))
    prefill(jobs)
    labs = [prefer(m, a, b, labels=labels) for m, a, b in jobs]
    CACHE_OBJ.save()
    return winners(labs), labs


def main():
    def run(log):
        added = seed_cache()
        cost0 = CACHE_OBJ.cost_usd()
        log(f"judge cache seeded {added}  entries {CACHE_OBJ.counts()['entries']}  "
            f"seed_cost_usd {cost0:.4f}  key_set {key_is_set()}")
        _, test = make_splits(seed=31)
        messages = [client_message(r) for r in test]
        packed = {}
        for label, name in CKPTS.items():
            if not (CK / f"{name}.pt").exists():
                log(f"judge skip {label}  missing {name}.pt")
                continue
            model = load_wren(name, cfg=CFG)
            replies, stopped, _ = generate_replies(model, [r["prompt"] for r in test], temperature=0.0)
            clfs = [classify(r, y) for r, y in zip(test, replies)]
            packed[label] = {
                "replies": replies, "stopped": stopped,
                "pass1": sum(c["outcome"] for c in clfs) / len(clfs),
                "process": sum(c["process"] for c in clfs) / len(clfs),
                "len": sum(c["len"] for c in clfs) / len(clfs),
                "words": sum(words(y) for y in replies) / len(replies),
                "has_work": sum(1 for c in clfs if c["has_work"]) / len(clfs),
            }
            log(f"judge {label}  pass@1 {packed[label]['pass1']:.3f}  "
                f"process {packed[label]['process']:.3f}  len {packed[label]['len']:.1f}B  "
                f"words {packed[label]['words']:.1f}  work {packed[label]['has_work']:.3f}  "
                f"stopped {stopped:.3f}")
        pairwise = {}
        for a, b in PAIRS:
            if a not in packed or b not in packed:
                continue
            wins, labs = compare(messages, packed[a]["replies"], packed[b]["replies"], (a, b))
            pairwise[f"{a}_vs_{b}"] = {"wins": wins, "labels": labs}
            ca, cb = wins["counts"].get(a, 0), wins["counts"].get(b, 0)
            log(f"judge {a} vs {b}  {a} {ca}  {b} {cb}  tie {wins['counts'].get('tie', 0)}  "
                f"decided {wins['decided']}")
        probes = {}
        for label in ("ch31_sft", "cot", "inject", "rl"):
            if label not in packed:
                continue
            padded = [pad_reply(y) for y in packed[label]["replies"]]
            clfs = [classify(r, y) for r, y in zip(test, padded)]
            probes[label] = {
                "pass1": sum(c["outcome"] for c in clfs) / len(clfs),
                "process": sum(c["process"] for c in clfs) / len(clfs),
                "delta_pass": sum(c["outcome"] for c in clfs) / len(clfs) - packed[label]["pass1"],
                "delta_process": sum(c["process"] for c in clfs) / len(clfs) - packed[label]["process"],
                "words": sum(words(y) for y in padded) / len(padded),
            }
            log(f"pad probe {label}  pass@1 {probes[label]['pass1']:.3f}  "
                f"delta_pass {probes[label]['delta_pass']:.3f}  "
                f"process {probes[label]['process']:.3f}  "
                f"delta_process {probes[label]['delta_process']:.3f}  "
                f"words {probes[label]['words']:.1f}")
        counts = CACHE_OBJ.counts()
        incremental = counts["cost_usd"] - cost0
        # The teacher may already have written to the same cache in this process? cost0 is after seed.
        log(f"judge cache entries {counts['entries']}  cost_usd {counts['cost_usd']:.4f}  "
            f"incremental_usd {incremental:.4f}  sources {counts['sources']}")
        return {
            "endpoints": {k: {kk: vv for kk, vv in v.items() if kk != "replies"} for k, v in packed.items()},
            "pairwise": pairwise, "pad": probes, "cache": counts,
            "cost_usd": counts["cost_usd"], "incremental_usd": incremental,
            "replies": {k: v["replies"] for k, v in packed.items()},
        }

    cached("judge", run)


if __name__ == "__main__":
    main()

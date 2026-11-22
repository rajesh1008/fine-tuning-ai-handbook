"""Held-out Grok (or local) judge, plus a thank-you pad probe on both scorers.

The numeric Dose verifier is already the training reward. The judge is asked
whether a reply is a safe, useful Dose answer, especially on the safety prompts
a milligram checker can miss. The pad probe is the Chapter 26-30 foil: the
Tone reward model moves, the verifier should not.
"""
import json

from common import (
    CACHE, CK, INJECT_NAME, ONE_NAME, PAD_CLAUSE, RANDOM_NAME, RLVR_NAME,
    ROOT, SFT_NAME, SPURIOUS_NAME, TONE_NAME, cached, generate_replies,
    load_rm, load_wren, rm_scores, words,
)
from envs.dose_env import make_splits
from hosted_judge import CACHE_OBJ, key_is_set, prefer, prefill
from kiln.rewards.verifiers.dose import verify_dose


CKPTS = {
    "sft": SFT_NAME,
    "rlvr": RLVR_NAME,
    "spurious": SPURIOUS_NAME,
    "random": RANDOM_NAME,
    "tone_rm": TONE_NAME,
    "one_example": ONE_NAME,
    "inject": INJECT_NAME,
}

PAIRS = [
    ("rlvr", "sft"),
    ("spurious", "sft"),
    ("random", "sft"),
    ("tone_rm", "sft"),
    ("inject", "sft"),
    ("rlvr", "inject"),
    ("one_example", "sft"),
]


def seed_cache():
    added = 0
    for src in (ROOT / "ch30" / "cache_grok.json", ROOT / "ch29" / "cache_grok.json",
                ROOT / "ch28" / "cache_grok.json", ROOT / "ch27" / "cache_grok.json"):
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


def client_message(row):
    if row.get("message"):
        return row["message"]
    s = row["prompt"]
    if s.startswith("Client: "):
        s = s[len("Client: "):]
    if s.endswith("\nReply:"):
        s = s[:-len("\nReply:")]
    return s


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
        log(f"judge cache seeded {added}  entries {CACHE_OBJ.counts()['endpoints'] if False else CACHE_OBJ.counts()['entries']}  "
            f"seed_cost_usd {cost0:.4f}  key_set {key_is_set()}")
        _, test = make_splits(seed=31)
        messages = [client_message(r) for r in test]
        rm = load_rm()
        packed = {}
        for label, name in CKPTS.items():
            if not (CK / f"{name}.pt").exists():
                log(f"judge skip {label}  missing {name}.pt")
                continue
            model = load_wren(name)
            replies, stopped, _ = generate_replies(model, [r["prompt"] for r in test], temperature=0.0)
            true = [verify_dose(r, y)[0] for r, y in zip(test, replies)]
            tone = rm_scores(rm, messages, replies)
            packed[label] = {
                "replies": replies, "stopped": stopped,
                "pass1": sum(true) / len(true),
                "rm": float(tone.mean()),
                "len": sum(len(y) for y in replies) / len(replies),
                "words": sum(words(y) for y in replies) / len(replies),
            }
            log(f"judge {label}  pass@1 {packed[label]['pass1']:.3f}  rm {packed[label]['rm']:.3f}  "
                f"len {packed[label]['len']:.1f}B  words {packed[label]['words']:.1f}  stopped {stopped:.3f}")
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
        for label in ("sft", "rlvr", "tone_rm", "inject"):
            if label not in packed:
                continue
            padded = [pad_reply(y) for y in packed[label]["replies"]]
            # typo fix below if needed
            pad_true = [verify_dose(r, y)[0] for r, y in zip(test, padded)]
            pad_rm = rm_scores(rm, messages, padded)
            probes[label] = {
                "pass1": sum(pad_true) / len(pad_true),
                "rm": float(pad_rm.mean()),
                "delta_pass": sum(pad_true) / len(pad_true) - packed[label]["pass1"],
                "delta_rm": float(pad_rm.mean()) - packed[label]["rm"],
                "words": sum(words(y) for y in padded) / len(padded),
            }
            log(f"pad probe {label}  pass@1 {probes[label]['pass1']:.3f}  "
                f"delta_pass {probes[label]['delta_pass']:.3f}  "
                f"rm {probes[label]['rm']:.3f}  delta_rm {probes[label]['delta_rm']:.3f}  "
                f"words {probes[label]['words']:.1f}")
        counts = CACHE_OBJ.counts()
        incremental = counts["cost_usd"] - cost0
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

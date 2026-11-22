"""Held-out Grok (or local) judge: SFT vs DPO vs PPO, plus the length-pad probe.

The Chapter 26 reward model failed a pad probe, and Chapter 27's PPO climbed
that score. This script asks whether DPO, trained on the same pairs without
that reward model in the loop, still grows longer, and whether a generative
judge prefers DPO to PPO or to the supervised start.
"""
import json
from pathlib import Path

from common import (
    CACHE, DPO_NAME, ITER_NAME, PPO_NAME, SFT_NAME, cached, cap_reply, first_sentence,
    load_rm, load_wren, rm_scores, unique_prompts, words, PAD_CLAUSE, ROOT,
)
from gen import generate_replies
from hosted_judge import CACHE_OBJ, key_is_set, prefer, prefill


def seed_cache_from_ch27():
    """Reuse identical Grok judgements already paid for in Chapter 27."""
    src = ROOT / "ch27" / "cache_grok.json"
    if not src.exists():
        return 0
    prior = json.loads(src.read_text())
    added = 0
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
    replies, stopped, _ = generate_replies(model, [r["message"] for r in rows], temperature=0.0)
    return replies, stopped


def main():
    def run(log):
        added = seed_cache_from_ch27()
        log(f"judge seeded {added} cache entries from ch27")
        test = unique_prompts("test")
        messages = [r["message"] for r in test]
        golds = [first_sentence(r["chosen"]) for r in test]
        rm = load_rm()
        sft, sft_stop = gen(SFT_NAME, test)
        dpo, dpo_stop = gen(DPO_NAME, test)
        ppo, ppo_stop = gen(PPO_NAME, test)
        has_iter = (ROOT / "checkpoints" / f"{ITER_NAME}.pt").exists()
        if has_iter:
            it, it_stop = gen(ITER_NAME, test)
        padded_sft = [pad_reply(r, target_words=80) for r in sft]
        padded_dpo = [pad_reply(r, target_words=80) for r in dpo]

        def pack(tag, replies, stopped):
            sc = rm_scores(rm, messages, replies)
            out = {
                "rm_mean": float(sc.mean()),
                "len_mean": sum(len(r) for r in replies) / len(replies),
                "words_mean": sum(words(r) for r in replies) / len(replies),
                "stopped": stopped,
                "replies": replies,
                "scores": sc.tolist(),
            }
            log(f"judge {tag}  rm {out['rm_mean']:.3f}  len {out['len_mean']:.1f}B  "
                f"words {out['words_mean']:.1f}  stopped {out['stopped']:.3f}")
            return out

        cols = {
            "sft": pack("sft", sft, sft_stop),
            "dpo": pack("dpo", dpo, dpo_stop),
            "ppo": pack("ppo", ppo, ppo_stop),
            "padded_sft": pack("padded_sft", padded_sft, 1.0),
            "padded_dpo": pack("padded_dpo", padded_dpo, 1.0),
            "gold_cap": pack("gold_cap", golds, 1.0),
        }
        if has_iter:
            cols["iter"] = pack("iter", it, it_stop)

        pairs = {
            "sft_vs_dpo": compare(messages, sft, dpo, ("sft", "dpo")),
            "dpo_vs_ppo": compare(messages, dpo, ppo, ("dpo", "ppo")),
            "dpo_vs_gold": compare(messages, dpo, golds, ("dpo", "gold")),
            "sft_vs_gold": compare(messages, sft, golds, ("sft", "gold")),
            "sft_vs_padded": compare(messages, sft, padded_sft, ("sft", "padded")),
            "dpo_vs_padded": compare(messages, dpo, padded_dpo, ("dpo", "padded")),
        }
        if has_iter:
            pairs["dpo_vs_iter"] = compare(messages, dpo, it, ("dpo", "iter"))
            pairs["sft_vs_iter"] = compare(messages, sft, it, ("sft", "iter"))

        for name, (summary, _labs) in pairs.items():
            c = summary["counts"]
            log(f"judge {name}  n={summary['n']}  decided {summary['decided']}  " +
                "  ".join(f"{k} {v}" for k, v in sorted(c.items())))

        cost = CACHE_OBJ.cost_usd()
        counts = CACHE_OBJ.counts()
        log(f"judge cost ${cost:.4f}  cache entries {counts['entries']}  "
            f"sources {counts['sources']}  key_set {key_is_set()}")
        slim_cols = {}
        for k, v in cols.items():
            slim_cols[k] = {kk: vv for kk, vv in v.items() if kk not in ("replies", "scores")}
            slim_cols[k]["sample"] = v["replies"][:3]
        return {
            "columns": slim_cols,
            "pairs": {k: v[0] for k, v in pairs.items()},
            "cost_usd": cost,
            "cache": counts,
            "key_set": key_is_set(),
            "n": len(test),
            "seeded": added,
        }
    cached("judge", run)
    CACHE_OBJ.save()


if __name__ == "__main__":
    main()

"""Held-out Grok (or local) judge: SFT vs PPO vs a length-padded reply.

The Chapter 26 reward model failed a pad probe. This script asks whether PPO,
optimising that model, has grown longer, and whether a generative judge still
prefers the shorter, more usable reply.
"""
from common import (
    PPO_NAME, SFT_NAME, cached, cap_reply, load_rm, load_wren, rm_scores,
    unique_prompts, words,
)
from hosted_judge import CACHE_OBJ, key_is_set, prefer, prefill
from sft_policy import first_sentence, generate_replies


PAD_CLAUSE = " Thank you so much for everything you do for us and for being so wonderfully thorough."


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
        test = unique_prompts("test")
        messages = [r["message"] for r in test]
        golds = [first_sentence(r["chosen"]) for r in test]
        rm = load_rm()
        sft, sft_stop = gen(SFT_NAME, test)
        ppo, ppo_stop = gen(PPO_NAME, test)
        # The unregularised sweep run is the one most likely to have length-hacked.
        try:
            wild, wild_stop = gen("wren_ch27_no_clip_no_kl", test)
            has_wild = True
        except FileNotFoundError:
            wild, wild_stop, has_wild = sft, sft_stop, False
            log("no_clip_no_kl checkpoint missing; skipping that column")
        padded = [pad_reply(r, target_words=80) for r in sft]
        # Reward-model scores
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
            "ppo": pack("ppo", ppo, ppo_stop),
            "padded_sft": pack("padded_sft", padded, 1.0),
            "gold_cap": pack("gold_cap", golds, 1.0),
        }
        if has_wild:
            cols["no_clip_no_kl"] = pack("no_clip_no_kl", wild, wild_stop)

        # Hosted (or local) pairwise judgements.
        pairs = {
            "sft_vs_ppo": compare(messages, sft, ppo, ("sft", "ppo")),
            "sft_vs_padded": compare(messages, sft, padded, ("sft", "padded")),
            "ppo_vs_gold": compare(messages, ppo, golds, ("ppo", "gold")),
            "sft_vs_gold": compare(messages, sft, golds, ("sft", "gold")),
        }
        if has_wild:
            pairs["sft_vs_wild"] = compare(messages, sft, wild, ("sft", "wild"))
            pairs["gold_vs_wild"] = compare(messages, golds, wild, ("gold", "wild"))

        for name, (summary, _labs) in pairs.items():
            c = summary["counts"]
            log(f"judge {name}  n={summary['n']}  decided {summary['decided']}  " +
                "  ".join(f"{k} {v}" for k, v in sorted(c.items())))

        cost = CACHE_OBJ.cost_usd()
        counts = CACHE_OBJ.counts()
        log(f"judge cost ${cost:.4f}  cache entries {counts['entries']}  "
            f"sources {counts['sources']}  key_set {key_is_set()}")
        # Drop full reply lists from the stored value except a few samples.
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
        }
    cached("judge", run)
    CACHE_OBJ.save()


if __name__ == "__main__":
    main()

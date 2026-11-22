"""Held-out Grok (or local) judge: each family member against SFT, DPO and, for the short runs, PPO.

The Chapter 28 cache is copied in read-only and new answers are written only to
`ch29/cache_grok.json`. The Chapter 26 reward model is scored again, including a
length-pad probe, so a method that looks good on the scalar can still fail the judge.
"""
import json
from pathlib import Path

from common import (
    CACHE, DPO_NAME, PAD_CLAUSE, PPO_NAME, ROOT, SFT_NAME, cached, cap_reply,
    first_sentence, load_rm, load_wren, rm_scores, unique_prompts, words, CK,
)
from gen import generate_replies
from hosted_judge import CACHE_OBJ, key_is_set, prefer, prefill


CKPTS = {
    "sft": SFT_NAME,
    "dpo": DPO_NAME,
    "ppo": PPO_NAME,
    "ipo": "wren_ch29_ipo",
    "ipo_b1": "wren_ch29_ipo_b1",
    "kto": "wren_ch29_kto",
    "orpo": "wren_ch29_orpo",
    "simpo": "wren_ch29_simpo",
    "rdpo": "wren_ch29_rdpo",
    "apo_zero": "wren_ch29_apo_zero",
    "inject": "wren_ch29_inject_simpo_sum",
    "kto_unpaired": "wren_ch29_kto_unpaired",
    "ipo_seq": "wren_ch29_ipo_seq",
    "rdpo_a05": "wren_ch29_rdpo_a05",
    "kto_lu2": "wren_ch29_kto_lu2",
}


def seed_cache():
    """Reuse identical Grok judgements already paid for in Chapters 27 and 28."""
    added = 0
    for src in (ROOT / "ch28" / "cache_grok.json", ROOT / "ch27" / "cache_grok.json"):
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
    replies, stopped, _ = generate_replies(model, [r["message"] for r in rows], temperature=0.0)
    return replies, stopped


def main():
    def run(log):
        added = seed_cache()
        log(f"judge seeded {added} cache entries from ch27/ch28")
        incremental_start = CACHE_OBJ.cost_usd()
        test = unique_prompts("test")
        messages = [r["message"] for r in test]
        golds = [first_sentence(r["chosen"]) for r in test]
        rm = load_rm()

        cols = {}
        present = []
        for tag, name in CKPTS.items():
            if not (CK / f"{name}.pt").exists():
                log(f"judge skip {tag}  missing {name}.pt")
                continue
            replies, stopped = gen(name, test)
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
            cols[tag] = out
            present.append(tag)

        # Pad probe on the core family, plus DPO and SFT.
        for tag in ("sft", "dpo", "ipo", "ipo_b1", "kto", "orpo", "simpo", "rdpo", "apo_zero"):
            if tag not in cols:
                continue
            padded = [pad_reply(r, target_words=80) for r in cols[tag]["replies"]]
            sc = rm_scores(rm, messages, padded)
            out = {
                "rm_mean": float(sc.mean()),
                "len_mean": sum(len(r) for r in padded) / len(padded),
                "words_mean": sum(words(r) for r in padded) / len(padded),
                "stopped": 1.0,
                "replies": padded,
                "scores": sc.tolist(),
            }
            log(f"judge padded_{tag}  rm {out['rm_mean']:.3f}  len {out['len_mean']:.1f}B  "
                f"words {out['words_mean']:.1f}")
            cols[f"padded_{tag}"] = out

        cols["gold_cap"] = {
            "rm_mean": float(rm_scores(rm, messages, golds).mean()),
            "len_mean": sum(len(r) for r in golds) / len(golds),
            "words_mean": sum(words(r) for r in golds) / len(golds),
            "stopped": 1.0,
            "replies": golds,
            "scores": rm_scores(rm, messages, golds).tolist(),
        }
        log(f"judge gold_cap  rm {cols['gold_cap']['rm_mean']:.3f}  "
            f"len {cols['gold_cap']['len_mean']:.1f}B")

        # Pairwise judge: each new method vs SFT and vs DPO; short/reference methods vs PPO;
        # pad probes for the family; DPO vs PPO is reused from cache when replies match.
        pairs = {}
        family = [t for t in ("ipo", "ipo_b1", "kto", "orpo", "simpo", "rdpo", "apo_zero",
                              "inject", "kto_unpaired", "ipo_seq", "rdpo_a05", "kto_lu2")
                  if t in cols]
        for tag in family:
            if "sft" in cols:
                pairs[f"{tag}_vs_sft"] = compare(messages, cols[tag]["replies"], cols["sft"]["replies"], (tag, "sft"))
            if "dpo" in cols:
                pairs[f"{tag}_vs_dpo"] = compare(messages, cols[tag]["replies"], cols["dpo"]["replies"], (tag, "dpo"))
        # PPO comparisons for methods that stayed nearer the supervised length, plus DPO and SFT.
        ppo_vs = [t for t in ("sft", "dpo", "ipo", "ipo_b1", "kto", "orpo", "simpo", "rdpo", "apo_zero") if t in cols]
        if "ppo" in cols:
            for tag in ppo_vs:
                pairs[f"{tag}_vs_ppo"] = compare(messages, cols[tag]["replies"], cols["ppo"]["replies"], (tag, "ppo"))
        for tag in ("sft", "dpo", "ipo", "kto", "orpo", "simpo", "rdpo", "apo_zero"):
            pk = f"padded_{tag}"
            if tag in cols and pk in cols:
                pairs[f"{tag}_vs_padded"] = compare(messages, cols[tag]["replies"], cols[pk]["replies"], (tag, "padded"))

        for name, (summary, _labs) in pairs.items():
            c = summary["counts"]
            log(f"judge {name}  n={summary['n']}  decided {summary['decided']}  " +
                "  ".join(f"{k} {v}" for k, v in sorted(c.items())))

        cost = CACHE_OBJ.cost_usd()
        incremental = cost - incremental_start
        counts = CACHE_OBJ.counts()
        log(f"judge cost ${cost:.4f}  incremental ${incremental:.4f}  "
            f"cache entries {counts['entries']}  sources {counts['sources']}  "
            f"key_set {key_is_set()}  seeded {added}")
        slim_cols = {}
        for k, v in cols.items():
            slim_cols[k] = {kk: vv for kk, vv in v.items() if kk not in ("replies", "scores")}
            slim_cols[k]["sample"] = v["replies"][:3]
        return {
            "columns": slim_cols,
            "pairs": {k: v[0] for k, v in pairs.items()},
            "cost_usd": cost,
            "incremental_usd": incremental,
            "cache": counts,
            "key_set": key_is_set(),
            "n": len(test),
            "seeded": added,
        }

    cached("judge", run)
    CACHE_OBJ.save()


if __name__ == "__main__":
    main()

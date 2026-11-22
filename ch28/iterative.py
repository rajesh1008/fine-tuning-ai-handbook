"""One on-policy DPO round: self-generated pairs labelled by the Chapter 26 reward model.

The starting policy is the Chapter 28 DPO checkpoint. Two temperature-1 samples
are drawn per training prompt; the reward model ranks them; pairs with a clear
margin become the new preference set. A frozen copy of the DPO policy is the
new reference. A small Grok subsample checks whether the reward model and the
held-out judge agree on those on-policy pairs.
"""
import random

import torch

from common import (
    BATCH, BETA, DPO_NAME, EPOCHS, ITER_NAME, LR, SEED, cached, load_rm, load_wren,
    rm_scores, unique_prompts, words,
)
from dpo_tone import train_dpo
from gen import generate_replies
from hosted_judge import CACHE_OBJ, key_is_set, prefer, prefill


MARGIN = 0.25
SAMPLES = 2
TEMP = 1.0
GROK_N = 12


def build_pairs(log):
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    policy = load_wren(DPO_NAME)
    rm = load_rm()
    prompts = unique_prompts("train")
    log(f"iter source prompts {len(prompts)}  samples {SAMPLES}  temp {TEMP}  min_margin {MARGIN}")
    rows = []
    for r in prompts:
        messages = [r["message"]] * SAMPLES
        replies, stopped, _ = generate_replies(policy, messages, temperature=TEMP)
        scores = rm_scores(rm, messages, replies)
        # Also compare the two samples to each other even if SAMPLES > 2, using the
        # best and worst scores so a single prompt yields at most one pair.
        vals = list(zip(replies, scores.tolist()))
        vals.sort(key=lambda x: x[1], reverse=True)
        best, worst = vals[0], vals[-1]
        margin = best[1] - worst[1]
        if best[0] != worst[0] and margin >= MARGIN:
            rows.append({
                "prompt_id": r["prompt_id"],
                "message": r["message"],
                "chosen": best[0],
                "rejected": worst[0],
                "kind": "on_policy",
                "rm_chosen": best[1],
                "rm_rejected": worst[1],
                "margin": margin,
                "source": "rm",
            })
    log(f"iter pairs kept {len(rows)} of {len(prompts)}  "
        f"mean margin {sum(r['margin'] for r in rows)/max(len(rows),1):.3f}  "
        f"mean chosen words {sum(words(r['chosen']) for r in rows)/max(len(rows),1):.1f}  "
        f"mean rejected words {sum(words(r['rejected']) for r in rows)/max(len(rows),1):.1f}")
    # A small Grok (or local) check on a subset of the new pairs.
    subset = rows[:GROK_N]
    if subset:
        jobs = [(r["message"], r["chosen"], r["rejected"]) for r in subset]
        prefill(jobs)
        labs = [prefer(m, a, b, labels=("chosen", "rejected")) for m, a, b in jobs]
        CACHE_OBJ.save()
        agree = sum(1 for x in labs if x == "chosen")
        disagree = sum(1 for x in labs if x == "rejected")
        ties = sum(1 for x in labs if x == "tie")
        log(f"iter grok-on-rm n={len(subset)}  agree {agree}  disagree {disagree}  tie {ties}  "
            f"cost ${CACHE_OBJ.cost_usd():.4f}  key_set {key_is_set()}")
        grok = {"n": len(subset), "agree": agree, "disagree": disagree, "tie": ties}
    else:
        grok = {"n": 0, "agree": 0, "disagree": 0, "tie": 0}
    slim_rows = [{k: r[k] for k in ("prompt_id", "kind", "rm_chosen", "rm_rejected", "margin", "source")}
                 for r in rows]
    return {"rows": rows, "slim": slim_rows, "grok": grok,
            "n_prompts": len(prompts), "n_kept": len(rows)}


def main():
    def run_pairs(log):
        return build_pairs(log)
    built = cached("iter_pairs", run_pairs)
    rows = built["rows"] if isinstance(built, dict) and "rows" in built else built

    def run_train(log):
        if len(rows) < 4:
            log(f"iter skip train, only {len(rows)} pairs")
            return {"skipped": True, "n_pairs": len(rows)}
        test = unique_prompts("test")
        # One shorter round: the new set is small.
        epochs = max(3, min(EPOCHS, 4))
        return train_dpo(log, DPO_NAME, rows, test, BETA, LR, epochs, min(BATCH, 4),
                         ITER_NAME, tag="iter", eval_every=1, freeze_ref=True, seed=SEED + 1)
    cached("iter_dpo", run_train, ckpt=ITER_NAME)


if __name__ == "__main__":
    main()

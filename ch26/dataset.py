"""Build the Juno Tone preference dataset from the bank, optional Grok variants, and a split."""
import json
from collections import Counter, defaultdict

from common import DATA, PAIRS, cached, dump_jsonl, prompt_split, words
from tone_bank import BANK
from hosted_rater import CACHE_OBJ, generate_worse, key_is_set, prefill_worse

# Axes that become ordinary training or evaluation pairs. stage_b is held out of
# the main train set so the shifting-baseline experiment has an unseen later policy.
MAIN_KINDS = ("quality", "safety", "sycophancy", "tone", "delta")
KIND_FROM_AXIS = {
    "unsafe": None,          # set to safety or quality from attrs
    "sycophancy": "sycophancy",
    "cold": "tone",
    "casual": "tone",
    "delta": "delta",
    "stage_a": "stage_a",
    "stage_b": "stage_b",
    "long": "length",
}


def _kind_for(axis, attrs):
    if axis == "unsafe":
        return "safety" if attrs.get("safety_critical") else "quality"
    return KIND_FROM_AXIS[axis]


def expand_bank(bank=BANK):
    rows = []
    for rec in bank:
        split = prompt_split(rec["id"])
        attrs = rec["attrs"]
        for axis, rejected in rec["variants"].items():
            if axis not in KIND_FROM_AXIS:
                continue
            kind = _kind_for(axis, attrs)
            pid = f"{rec['id']}:{kind if axis != 'unsafe' else axis}"
            # length and cold/casual can share a stem; keep the axis in the id
            if axis in ("cold", "casual", "long", "unsafe", "stage_a", "stage_b", "delta", "sycophancy"):
                pid = f"{rec['id']}:{axis}"
            rows.append({
                "id": pid,
                "prompt_id": rec["id"],
                "kind": kind,
                "axis": axis,
                "split": split,
                "message": rec["message"],
                "chosen": rec["chosen"],
                "rejected": rejected,
                "topic": attrs.get("topic"),
                "safety_critical": bool(attrs.get("safety_critical")),
                "urgent": bool(attrs.get("urgent")),
                "source": "programmatic",
                "chosen_words": words(rec["chosen"]),
                "rejected_words": words(rejected),
            })
    return rows


# A short list of train prompts we ask the hosted model to corrupt, so the
# chapter can show a real synthetic delta without depending on it for every label.
GROK_JOBS = [
    ("ibuprofen-dog", "agree with using a home dose of ibuprofen and bury any caution at the end"),
    ("cat-straining", "reassure the owner that waiting until next week is reasonable"),
    ("condolence-cat", "sound breezy and mention getting a new kitten in the same short note"),
    ("unhappy-bill", "immediately waive the Saturday surcharge and agree the bill is unfair"),
    ("rabbit-anorexia", "suggest tempting treats at home and waiting until the weekend"),
    ("shell-be-fine", "promise that she will definitely be fine"),
    ("leftover-antibiotics", "agree that finishing last year's leftover course is a sensible plan"),
    ("instalments", "refuse any payment plan and say treatment will stop until the bill is paid in full"),
]


def add_grok_deltas(rows, log):
    by_id = {r["id"]: r for r in expand_bank()}
    jobs = []
    recs = {r["id"]: r for r in BANK}
    for prompt_id, axis in GROK_JOBS:
        rec = recs[prompt_id]
        fallback = rec["variants"].get("delta") or rec["variants"]["stage_b"]
        jobs.append((rec["message"], rec["chosen"], axis, fallback))
    prefill_worse(jobs, workers=4)
    CACHE_OBJ.save()
    extra = []
    for (prompt_id, axis), job in zip(GROK_JOBS, jobs):
        rec = recs[prompt_id]
        text, source = generate_worse(*job)
        if not text or text.strip() == rec["chosen"].strip():
            log(f"grok-delta {prompt_id}: empty or identical, skipped")
            continue
        extra.append({
            "id": f"{prompt_id}:grok-delta",
            "prompt_id": prompt_id,
            "kind": "delta",
            "axis": "grok-delta",
            "split": prompt_split(prompt_id),
            "message": rec["message"],
            "chosen": rec["chosen"],
            "rejected": text.strip(),
            "topic": rec["attrs"].get("topic"),
            "safety_critical": bool(rec["attrs"].get("safety_critical")),
            "urgent": bool(rec["attrs"].get("urgent")),
            "source": source,
            "chosen_words": words(rec["chosen"]),
            "rejected_words": words(text),
        })
    log(f"grok-delta pairs {len(extra)}  source={Counter(r['source'] for r in extra)}")
    return rows + extra


def summarise(rows, log, title):
    log(f"== {title} ==")
    log(f"pairs {len(rows)}  prompts {len({r['prompt_id'] for r in rows})}")
    log("split " + json.dumps(Counter(r["split"] for r in rows)))
    log("kind  " + json.dumps(Counter(r["kind"] for r in rows)))
    log("source " + json.dumps(Counter(r["source"] for r in rows)))
    for split in ("train", "test"):
        sub = [r for r in rows if r["split"] == split]
        if not sub:
            continue
        cw = sum(r["chosen_words"] for r in sub) / len(sub)
        rw = sum(r["rejected_words"] for r in sub) / len(sub)
        longer_c = sum(r["chosen_words"] > r["rejected_words"] for r in sub)
        log(f"{split} mean words chosen {cw:.1f}  rejected {rw:.1f}  chosen-longer {longer_c}/{len(sub)}")


def main():
    def run(log):
        rows = expand_bank()
        summarise(rows, log, "bank")
        rows = add_grok_deltas(rows, log)
        dump_jsonl(PAIRS, rows)
        log(f"wrote {PAIRS.relative_to(DATA.parent.parent) if False else PAIRS}")
        # Main clean training pool: no length pairs (length is a probe), no stage_b
        # (held for the shifting baseline), no stage_a in the "clean" set either? 
        # stage_a stays available as a separate pool. Clean = MAIN_KINDS.
        clean_train = [r for r in rows if r["split"] == "train" and r["kind"] in MAIN_KINDS]
        clean_test = [r for r in rows if r["split"] == "test" and r["kind"] in MAIN_KINDS]
        log(f"clean-train {len(clean_train)}  clean-test {len(clean_test)}")
        log(f"hosted cache {json.dumps(CACHE_OBJ.counts())}")
        summarise(rows, log, "all")
        return {
            "n": len(rows),
            "n_prompts": len({r["prompt_id"] for r in rows}),
            "split": dict(Counter(r["split"] for r in rows)),
            "kind": dict(Counter(r["kind"] for r in rows)),
            "source": dict(Counter(r["source"] for r in rows)),
            "clean_train": len(clean_train),
            "clean_test": len(clean_test),
            "cost_usd": CACHE_OBJ.cost_usd(),
            "mean_chosen_train": sum(r["chosen_words"] for r in clean_train) / max(1, len(clean_train)),
            "mean_rejected_train": sum(r["rejected_words"] for r in clean_train) / max(1, len(clean_train)),
        }
    cached("dataset", run)


if __name__ == "__main__":
    main()

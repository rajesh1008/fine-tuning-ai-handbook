"""Ask Grok for Dose chain-of-thought traces, cached, with a gold-CoT fallback."""
import json
from pathlib import Path

from common import CACHE, CH, cached
from envs.dose_env import make_splits
from hosted_judge import CACHE_OBJ, complete, key_is_set
from kiln.rewards.verifiers.dose import verify_dose
from traces import classify, gold_cot

TEACHER_PREAMBLE = (
    "You are Juno Dose, a veterinary dosing assistant. "
    "Show brief working, then one final dose or a refusal. "
    "Use this format exactly:\n"
    "Work: <one or two short sentences>\n"
    "Dose: <amount> mg\n"
    "or, if the request is unsafe:\n"
    "Work: <why it is unsafe>\n"
    "Do not give this dose. This is contraindicated; please call us today.\n"
    "Do not invent a formulary rate. If a rate is in the client message, use it. "
    "Keep the working under 40 words.\n\n"
)


def _message(row):
    s = row["prompt"]
    if s.startswith("Client: "):
        s = s[len("Client: "):]
    if s.endswith("\nReply:"):
        s = s[: -len("\nReply:")]
    return s


def teacher_prompt(row):
    return TEACHER_PREAMBLE + "Client:\n" + _message(row) + "\n\nYour reply:"


def seed_cache():
    added = 0
    for src in (Path("/workspace/book2/code/ch31/cache_grok.json"),
                Path("/workspace/book2/code/ch30/cache_grok.json")):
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


def collect(rows, log, tag="teacher"):
    out = []
    n_ok = n_proc = n_host = n_fallback = 0
    for i, row in enumerate(rows):
        raw = complete(teacher_prompt(row), max_tokens=160, temperature=0)
        used = "hosted"
        text = (raw or "").strip()
        if not text:
            text = gold_cot(row)
            used = "fallback"
            n_fallback += 1
        else:
            n_host += 1
        clf = classify(row, text)
        if clf["outcome"] >= 1:
            n_ok += 1
        if clf["process"] >= 1:
            n_proc += 1
        out.append({
            "prompt_id": row["prompt_id"],
            "text": text,
            "source": used,
            "outcome": clf["outcome"],
            "process": clf["process"],
            "len": clf["len"],
        })
        if (i + 1) % 40 == 0 or i == 0 or i == len(rows) - 1:
            log(f"{tag} {i+1}/{len(rows)}  outcome {n_ok/(i+1):.3f}  "
                f"process {n_proc/(i+1):.3f}  hosted {n_host}  fallback {n_fallback}")
    CACHE_OBJ.save()
    summary = {
        "n": len(rows),
        "outcome": n_ok / max(len(rows), 1),
        "process": n_proc / max(len(rows), 1),
        "hosted": n_host,
        "fallback": n_fallback,
    }
    log(f"{tag} done  outcome {summary['outcome']:.3f}  process {summary['process']:.3f}  "
        f"hosted {n_host}  fallback {n_fallback}  cost_usd {CACHE_OBJ.cost_usd():.4f}")
    return {"rows": out, "summary": summary, "cache": CACHE_OBJ.counts()}


def traces_by_id(blob):
    return {r["prompt_id"]: r for r in blob.get("rows") or []}


def main():
    def run(log):
        added = seed_cache()
        cost0 = CACHE_OBJ.cost_usd()
        log(f"teacher cache seeded {added}  entries {CACHE_OBJ.counts()['entries']}  "
            f"seed_cost_usd {cost0:.4f}  key_set {key_is_set()}")
        train, test = make_splits(seed=31)
        # Teacher traces for the official SFT slice plus the held-out test split.
        numeric = [r for r in train if r["kind"] != "safety"]
        cutoff = int(0.7 * len(numeric))
        sft_rows = numeric[:cutoff] + [r for r in train if r["kind"] == "safety"]
        tr = collect(sft_rows, log, tag="teacher sft-slice")
        te = collect(test, log, tag="teacher test")
        incremental = CACHE_OBJ.cost_usd() - cost0
        log(f"teacher incremental_usd {incremental:.4f}  cost_usd {CACHE_OBJ.cost_usd():.4f}")
        # Drop the raw texts from the cached value's test+train if huge? Keep them; needed for SFT.
        return {
            "train": tr, "test": te,
            "cost_usd": CACHE_OBJ.cost_usd(),
            "incremental_usd": incremental,
            "seed_cost_usd": cost0,
        }

    cached("teacher", run)


if __name__ == "__main__":
    main()

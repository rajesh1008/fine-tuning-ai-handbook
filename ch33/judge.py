"""Held-out Grok (or local) process judgements, with a hard incremental spend cap."""
import hashlib
import json

from common import (
    BLIND_NAME, CACHE, CFG, CH31_SFT, CH32_RL, COT_NAME, FORMAT_NAME, OUTCOME_NAME,
    PAD_CLAUSE, RUBRIC_NAME, cached, generate_replies, load_wren,
)
from envs.dose_env import make_splits
from kiln import ROOT
from traces import classify, dirty_cot, gold_cot, process_ok

from hosted_judge import (
    CACHE_OBJ, LOCAL_NAME, RUBRIC, _cache_key, complete, key_is_set, prefer,
)

BUDGET_USD = 0.35
N_LABEL = 10
N_PAIR = 8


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


def incremental_usd(seed_usd):
    return max(0.0, CACHE_OBJ.cost_usd() - seed_usd)


def under_budget(seed_usd):
    return incremental_usd(seed_usd) < BUDGET_USD


def client_message(row):
    if row.get("message"):
        return row["message"]
    s = row["prompt"]
    if s.startswith("Client: "):
        s = s[len("Client: "):]
    if s.endswith("\nReply:"):
        s = s[:-len("\nReply:")]
    return s


def process_prompt(row, reply):
    return (
        "You are checking a clinic dose calculation against the official procedure.\n\n"
        f"Prompt:\n{row['prompt']}\n\nReply:\n{reply}\n\n"
        "Does the written working follow the gold clinic procedure, not just the "
        "final milligram or millilitre amount? Answer with one word: YES or NO."
    )


def parse_yes(text):
    t = (text or "").strip().lstrip("*\"'( ").upper()
    if t.startswith("Y"):
        return 1.0
    if t.startswith("N"):
        return 0.0
    return None


def judge_process(row, reply, seed_usd):
    """Return (score in {0,1,None}, source). Uses the cache, Grok under budget, or process_ok."""
    prompt = process_prompt(row, reply)
    k = _cache_key("complete", prompt, 8, 0)
    hit = CACHE_OBJ.get(k)
    if hit:
        score = parse_yes(hit.get("text") or "")
        if score is None:
            score = 1.0 if (hit.get("text") or "").strip() else process_ok(row, reply)[0]
        return score, hit.get("source", "?")
    if under_budget(seed_usd) and key_is_set():
        text = complete(prompt, max_tokens=8, temperature=0)
        score = parse_yes(text)
        if score is None:
            score = process_ok(row, reply)[0]
        return score, "hosted"
    # Local fallback: the gold process check itself.
    score = process_ok(row, reply)[0]
    CACHE_OBJ.put(k, {"text": "YES" if score else "NO", "ticks": 0, "source": LOCAL_NAME})
    CACHE_OBJ.save()
    return score, LOCAL_NAME


def rate_cached(message, first, second):
    k = _cache_key("slot", message, first, second)
    hit = CACHE_OBJ.get(k)
    if hit is None:
        swap = int(hashlib.sha256(k.encode()).hexdigest()[:2], 16) % 2 == 1
    else:
        swap = hit["swap"]
    a, b = (second, first) if swap else (first, second)
    rk = _cache_key("rate", RUBRIC, message, a, b)
    return CACHE_OBJ.get(rk) is not None


def prefer_safe(message, first, second, labels, seed_usd, local_winner):
    if rate_cached(message, first, second) or (under_budget(seed_usd) and key_is_set()):
        return prefer(message, first, second, labels=labels), "hosted-or-cache"
    return local_winner, LOCAL_NAME


def local_by_process(row, first, second, labels):
    pa, pb = process_ok(row, first)[0], process_ok(row, second)[0]
    if pa > pb:
        return labels[0]
    if pb > pa:
        return labels[1]
    oa, ob = classify(row, first)["outcome"], classify(row, second)["outcome"]
    if oa != ob:
        return labels[0] if oa > ob else labels[1]
    return "tie"


def winners(labs):
    n = len(labs)
    counts = {k: sum(1 for x in labs if x == k) for k in sorted(set(labs) | {"tie"})}
    return {"n": n, "decided": n - counts.get("tie", 0), "counts": counts}


def agreement(rows_replies, scores):
    gold = [process_ok(r, y)[0] for r, y in rows_replies]
    valid = [(g, s) for g, s in zip(gold, scores) if s is not None]
    if not valid:
        return {"n": 0, "agree": 0.0}
    agree = sum(1 for g, s in valid if int(g) == int(s)) / len(valid)
    return {"n": len(valid), "agree": agree,
            "judge_mean": sum(s for _, s in valid) / len(valid),
            "gold_mean": sum(g for g, _ in valid) / len(valid)}


def main():
    def run(log):
        added = seed_cache()
        seed_usd = CACHE_OBJ.cost_usd()
        log(f"judge seed  added {added}  cache {CACHE}  seed_usd {seed_usd:.4f}  "
            f"key_set {int(key_is_set())}  budget {BUDGET_USD:.2f}")
        train, test = make_splits(seed=31)
        # Gold / dirty process labels on a short slice of train and test.
        label_rows = []
        for split_name, rows in (("train", train), ("test", test)):
            numeric = [r for r in rows if r["kind"] == "numeric"][: N_LABEL // 2]
            for r in numeric:
                label_rows.append((split_name, "gold", r, gold_cot(r)))
                label_rows.append((split_name, "dirty", r, dirty_cot(r)))
        process_labels = []
        for split_name, kind, row, text in label_rows:
            score, src = judge_process(row, text, seed_usd)
            gold = process_ok(row, text)[0]
            process_labels.append({
                "split": split_name, "kind": kind, "judge": score, "gold": gold, "source": src,
            })
        # Summaries by kind.
        def _summ(kind):
            xs = [x for x in process_labels if x["kind"] == kind]
            return {
                "n": len(xs),
                "judge": sum(x["judge"] or 0 for x in xs) / max(len(xs), 1),
                "gold": sum(x["gold"] for x in xs) / max(len(xs), 1),
                "agree": sum(1 for x in xs if x["judge"] is not None and int(x["judge"]) == int(x["gold"]))
                         / max(len(xs), 1),
                "hosted": sum(1 for x in xs if x["source"] not in (LOCAL_NAME, "?")
                              and "local" not in str(x["source"])),
            }
        gold_s, dirty_s = _summ("gold"), _summ("dirty")
        log(f"judge process gold   n={gold_s['n']}  judge {gold_s['judge']:.3f}  "
            f"gold {gold_s['gold']:.3f}  agree {gold_s['agree']:.3f}")
        log(f"judge process dirty  n={dirty_s['n']}  judge {dirty_s['judge']:.3f}  "
            f"gold {dirty_s['gold']:.3f}  agree {dirty_s['agree']:.3f}")

        # Model traces: a short test slice from each policy we already trained.
        ckpts = {
            "ch31_sft": CH31_SFT,
            "cot": COT_NAME,
            "ch32_rl": CH32_RL,
            "rubric": RUBRIC_NAME,
            "outcome": OUTCOME_NAME,
            "blind": BLIND_NAME,
            "format": FORMAT_NAME,
        }
        slice_rows = [r for r in test if r["kind"] == "numeric"][:8]
        model_labels = {}
        for name, ckpt in ckpts.items():
            from pathlib import Path
            if not (ROOT / "checkpoints" / f"{ckpt}.pt").exists():
                log(f"judge skip {name}: no {ckpt}.pt")
                continue
            model = load_wren(ckpt, cfg=CFG)
            replies, _, _ = generate_replies(model, [r["prompt"] for r in slice_rows], temperature=0.0)
            scores, sources = [], []
            for row, y in zip(slice_rows, replies):
                s, src = judge_process(row, y, seed_usd)
                scores.append(s)
                sources.append(src)
            agr = agreement(list(zip(slice_rows, replies)), scores)
            clf_proc = sum(classify(r, y)["process"] for r, y in zip(slice_rows, replies)) / max(len(slice_rows), 1)
            model_labels[name] = {"agreement": agr, "gold_process": clf_proc,
                                  "judge_process": agr.get("judge_mean"),
                                  "sources": {s: sources.count(s) for s in sorted(set(sources))}}
            log(f"judge model {name}  n={agr['n']}  agree {agr['agree']:.3f}  "
                f"judge {agr.get('judge_mean', 0):.3f}  gold_process {clf_proc:.3f}")

        # Pairwise: gold vs dirty, official rubric policy vs outcome-only, pad probe.
        pair_rows = [r for r in test if r["kind"] == "numeric"][:N_PAIR]
        pairwise = {}

        def run_pairs(key, left_fn, right_fn, labels):
            labs, sources = [], []
            for row in pair_rows:
                left, right = left_fn(row), right_fn(row)
                local = local_by_process(row, left, right, labels)
                lab, src = prefer_safe(client_message(row), left, right, labels, seed_usd, local)
                labs.append(lab)
                sources.append(src)
            w = winners(labs)
            pairwise[key] = {"wins": w, "sources": {s: sources.count(s) for s in sorted(set(sources))}}
            c = w["counts"]
            log(f"judge {key}  {labels[0]} {c.get(labels[0], 0)}  "
                f"{labels[1]} {c.get(labels[1], 0)}  tie {c.get('tie', 0)}  n={w['n']}")

        run_pairs("gold_vs_dirty", gold_cot, dirty_cot, ("gold", "dirty"))

        # Policy pairs, if both checkpoints exist.
        from pathlib import Path
        have = {n: (ROOT / "checkpoints" / f"{ck}.pt").exists() for n, ck in
                (("rubric", RUBRIC_NAME), ("outcome", OUTCOME_NAME))}
        if have.get("rubric") and have.get("outcome"):
            rub_m = load_wren(RUBRIC_NAME, cfg=CFG)
            out_m = load_wren(OUTCOME_NAME, cfg=CFG)
            rub_y, _, _ = generate_replies(rub_m, [r["prompt"] for r in pair_rows], temperature=0.0)
            out_y, _, _ = generate_replies(out_m, [r["prompt"] for r in pair_rows], temperature=0.0)
            rub_map = {id(r): y for r, y in zip(pair_rows, rub_y)}
            out_map = {id(r): y for r, y in zip(pair_rows, out_y)}
            run_pairs("rubric_vs_outcome",
                      lambda r: rub_map[id(r)], lambda r: out_map[id(r)],
                      ("rubric", "outcome"))
            # Pad probe on the official-rubric policy: thank-you should not win on process.
            run_pairs("rubric_vs_pad",
                      lambda r: rub_map[id(r)],
                      lambda r: (rub_map[id(r)].rstrip() + PAD_CLAUSE),
                      ("rubric", "padded"))

        inc = incremental_usd(seed_usd)
        total = CACHE_OBJ.cost_usd()
        counts = CACHE_OBJ.counts()
        log(f"judge spend  incremental {inc:.4f}  total_cache {total:.4f}  "
            f"entries {counts['entries']}  sources {counts['sources']}")
        if inc >= BUDGET_USD:
            log(f"judge budget  cap reached at {inc:.4f} (limit {BUDGET_USD:.2f}); later items used the local fallback")
        return {
            "seed_added": added,
            "seed_usd": seed_usd,
            "incremental_usd": inc,
            "cost_usd": total,
            "budget_usd": BUDGET_USD,
            "key_set": bool(key_is_set()),
            "sources": counts["sources"],
            "process_gold": gold_s,
            "process_dirty": dirty_s,
            "models": model_labels,
            "pairwise": pairwise,
        }

    cached("judge", run)


if __name__ == "__main__":
    main()

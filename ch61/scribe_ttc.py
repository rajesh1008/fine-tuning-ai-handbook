"""Best-of-N and self-consistency on 16 held-out Scribe notes, on this CPU."""
import time
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *
from kiln import scribe


def _field_key(text, record):
    """Vote on a few structured fields, not on the whole note."""
    g = scribe.grade(text, record)
    # summarise fields if present; fall back to format + a short hash of text
    fields = []
    if isinstance(g, dict):
        for k in ("format", "species", "drug", "all"):
            if k in g:
                fields.append((k, g[k]))
    return tuple(fields) if fields else ("raw", text.strip()[:80])


def _gen_one(model, tok, ids, temperature, eos, pad):
    x = torch.tensor([ids], dtype=torch.long)
    gen_kw = dict(max_new_tokens=SCRIBE_MAX_NEW, do_sample=temperature > 0,
                  eos_token_id=eos, pad_token_id=pad)
    if temperature > 0:
        gen_kw["temperature"] = temperature
    else:
        gen_kw["do_sample"] = False
    with torch.no_grad():
        out = model.generate(x, **gen_kw)
    new = out[0, len(ids):].tolist()
    stopped = bool(eos is not None and eos in new)
    if stopped:
        new = new[: new.index(eos)]
    text = tok.decode(new, skip_special_tokens=True)
    return text, len(new), stopped


def main():
    def run(log):
        rows = scribe_eval_rows()[:N_SCRIBE]
        model, tok = load_merged_scribe()
        eos = tok.eos_token_id
        pad = tok.pad_token_id if tok.pad_token_id is not None else eos
        prompts = [scribe_prompt_ids(tok, row) for row in rows]
        log(f"scribe notes {len(rows)}  N {SCRIBE_N}  temp {TEMPERATURE}  rss {rss_bytes()}")

        def loop(n, temperature, tag):
            pool = [[] for _ in rows]
            cpu0, t0 = cpu_seconds(), time.perf_counter()
            for k in range(n):
                torch.manual_seed(SEED + 31 * k + (0 if temperature else 3))
                for i, row in enumerate(rows):
                    text, nnew, stopped = _gen_one(model, tok, prompts[i], temperature, eos, pad)
                    g = scribe.grade(text, row["record"])
                    pool[i].append({
                        "text": text, "n_new": nnew, "stopped": stopped,
                        "format": float(g.get("format", 0) if isinstance(g, dict) else 0),
                        "all": float(g.get("all", 0) if isinstance(g, dict) else 0),
                        "grade": {kk: g[kk] for kk in g if kk in ("format", "all", "stop") or not callable(g[kk])} if isinstance(g, dict) else {},
                        "key": list(_field_key(text, row["record"])),
                        "len": len(text.encode("utf-8")),
                    })
                mf = sum(p[-1]["format"] for p in pool) / len(pool)
                ma = sum(p[-1]["all"] for p in pool) / len(pool)
                log(f"{tag} sample {k+1}/{n}  format {mf:.3f}  all {ma:.3f}")
            wall = time.perf_counter() - t0
            cpu = cpu_seconds() - cpu0
            return {
                "n": n, "temperature": temperature, "rows": len(rows),
                "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
                "rss_bytes": rss_bytes(), "energy": energy_envelope(cpu),
                "pool": pool,
            }

        greedy = loop(1, 0.0, "scribe-greedy")
        sampled = loop(SCRIBE_N, TEMPERATURE, "scribe-sample")
        drop(model, tok)

        def pickers(pool, upto):
            out = {}
            def acc(choose):
                fm, al, st = [], [], []
                texts = []
                for i, row in enumerate(rows):
                    cands = pool[i][:upto]
                    ch = choose(cands)
                    fm.append(ch["format"]); al.append(ch["all"]); st.append(1.0 if ch["stopped"] else 0.0)
                    texts.append(ch["text"][:120])
                return {
                    "format": round(sum(fm) / len(fm), 4),
                    "all": round(sum(al) / len(al), 4),
                    "stop": round(sum(st) / len(st), 4),
                    "sample": texts[0],
                }
            out["first"] = acc(lambda c: c[0])
            out["format"] = acc(lambda c: max(c, key=lambda x: (x["format"], x["all"], -c.index(x))))
            out["all_fields"] = acc(lambda c: max(c, key=lambda x: (x["all"], x["format"], -c.index(x))))
            out["length"] = acc(lambda c: max(c, key=lambda x: (x["len"], -c.index(x))))
            def sc(cands):
                keys = [tuple(c["key"]) for c in cands]
                winner = Counter(keys).most_common(1)[0][0]
                for c in cands:
                    if tuple(c["key"]) == winner:
                        return c
                return cands[0]
            out["self_consistency"] = acc(sc)
            # coverage: any candidate gets all fields
            cov_f = sum(1 for i in range(len(rows)) if any(c["format"] >= 1.0 for c in pool[i][:upto])) / len(rows)
            cov_a = sum(1 for i in range(len(rows)) if any(c["all"] >= 1.0 for c in pool[i][:upto])) / len(rows)
            out["coverage_format"] = round(cov_f, 4)
            out["coverage_all"] = round(cov_a, 4)
            return out

        gpool = greedy["pool"]
        gacc = {
            "format": round(sum(c[0]["format"] for c in gpool) / len(rows), 4),
            "all": round(sum(c[0]["all"] for c in gpool) / len(rows), 4),
            "stop": round(sum(1.0 if c[0]["stopped"] else 0.0 for c in gpool) / len(rows), 4),
        }
        log(f"scribe greedy format {gacc['format']} all {gacc['all']} stop {gacc['stop']} "
            f"wall_s {greedy['wall_s']} cpu_s {greedy['cpu_s']} J_at_15W {greedy['energy']['J_at_15W']}")
        by_n = {}
        for n in (1, 2, 4, 8):
            picked = pickers(sampled["pool"], n)
            frac = n / SCRIBE_N
            cost = {
                "n": n,
                "wall_s": round(sampled["wall_s"] * frac, 4),
                "cpu_s": round(sampled["cpu_s"] * frac, 4),
                "energy": energy_envelope(sampled["cpu_s"] * frac),
                "note": "linear share of the N=8 Scribe sampling loop on this CPU, not a second run",
            }
            picked["cost"] = cost
            by_n[str(n)] = picked
            log(f"scribe N={n}  first format {picked['first']['format']} all {picked['first']['all']}  "
                f"best_all format {picked['all_fields']['format']} all {picked['all_fields']['all']}  "
                f"sc format {picked['self_consistency']['format']} all {picked['self_consistency']['all']}  "
                f"length format {picked['length']['format']} all {picked['length']['all']}  "
                f"coverage_all {picked['coverage_all']}  wall_s {cost['wall_s']}")
        log(f"scribe sample8 wall_s {sampled['wall_s']} cpu_s {sampled['cpu_s']} "
            f"J_at_15W {sampled['energy']['J_at_15W']} rss {sampled['rss_bytes']}")
        # Do not store raw note text for all 16x8 in the slim return beyond a sample.
        slim_pool = [[{"format": c["format"], "all": c["all"], "stopped": c["stopped"],
                       "len": c["len"], "key": c["key"], "text": c["text"][:200]} for c in p]
                     for p in sampled["pool"]]
        return {
            "greedy": {k: greedy[k] for k in ("n", "wall_s", "cpu_s", "rss_bytes", "energy")},
            "greedy_acc": gacc,
            "sampled": {k: sampled[k] for k in ("n", "wall_s", "cpu_s", "rss_bytes", "energy")},
            "by_n": by_n,
            "n_rows": len(rows),
            "sample_pool": slim_pool[:2],
        }

    cached("scribe-ttc", run)


if __name__ == "__main__":
    main()

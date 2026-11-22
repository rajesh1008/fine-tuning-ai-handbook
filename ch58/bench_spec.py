"""Speculative decoding: unadapted slice, trained 2-layer draft, n-gram, gamma sweep."""
from ch58.common import *
from ch58.train_draft import load_trained_draft
from serve.scratch_server.engine import ScratchEngine, generate_kv
from serve.scratch_server.spec import generate_spec, make_layer_draft


def pack(outs, stats, total, rows, tok):
    decoded = [decode_out(tok, o[0], o[1]) for o in outs]
    g = grade_outs(decoded, rows)
    g["total_s"] = round(total, 4)
    g["mean_ttft_s"] = round(sum(s["ttft_s"] for s in stats) / len(stats), 4)
    g["mean_prefill_ms"] = round(sum(s["prefill_ms"] for s in stats) / len(stats), 4)
    prop = sum(s.get("proposed", 0) for s in stats)
    acc = sum(s.get("accepted", 0) for s in stats)
    g["accept_rate"] = round(acc / prop, 4) if prop else 0.0
    g["proposed"] = prop
    g["accepted"] = acc
    g["mean_draft_ms"] = round(sum(s["mean_draft_ms"] for s in stats) / len(stats), 4)
    g["mean_verify_ms"] = round(sum(s["mean_verify_ms"] for s in stats) / len(stats), 4)
    g["verify_calls"] = int(sum(s["verify_calls"] for s in stats))
    g["ngram_hits"] = int(sum(s.get("ngram_hits", 0) for s in stats))
    g["mean_new_stats"] = round(sum(s["n_new"] for s in stats) / len(stats), 2)
    g["n"] = len(outs)
    return g, decoded, [o[0] for o in outs]


def run_spec(engine, pids, **kw):
    import time
    outs, stats = [], []
    t0 = time.perf_counter()
    for ids in pids:
        outs.append(generate_spec(engine, ids, max_new=MAX_NEW, **kw))
        stats.append(outs[-1][2])
    return outs, stats, time.perf_counter() - t0


def main():
    model, tok = load_merged_scribe()
    rows = notes()
    pids = prompts_for(tok, rows)
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
    generate_kv(eng, pids[0], max_new=8)  # warmup
    base_ids = results()["grade-fp32-16"]["value"] if "grade-fp32-16" in results() else None

    def greedy_tokens(log):
        # tokens to compare against; reuse clock from grade-fp32-16 for time, re-run for ids
        import time
        outs = []
        t0 = time.perf_counter()
        for ids in pids:
            outs.append(generate_kv(eng, ids, max_new=MAX_NEW))
        total = time.perf_counter() - t0
        toks = [o[0] for o in outs]
        log(f"greedy_tokens n {len(toks)} total_s {total:.4f}")
        return {"ids": toks, "total_s": round(total, 4)}

    greedy = cached("greedy-ids-16", greedy_tokens)

    def unadapted(log):
        draft = make_layer_draft(model, DRAFT_LAYERS)
        outs, stats, total = run_spec(eng, pids, draft_model=draft, gamma=4)
        g, _, ids = pack(outs, stats, total, rows, tok)
        g["match_greedy"] = ids == greedy["ids"]
        base_t = results()["grade-fp32-16"]["value"]["total_s"]
        g["speedup"] = round(base_t / g["total_s"], 3)
        log(f"unadapted format {g['format']} all {g['all']} stopped {g['stopped']} "
            f"mean_new {g['mean_new']} total_s {g['total_s']} accept_rate {g['accept_rate']} "
            f"match_greedy {g['match_greedy']} speedup {g['speedup']} "
            f"mean_draft_ms {g['mean_draft_ms']} mean_verify_ms {g['mean_verify_ms']}")
        drop(draft)
        return g

    cached("spec-unadapted-16", unadapted)

    trained = load_trained_draft(model)

    def one_gamma(gamma):
        def run(log):
            outs, stats, total = run_spec(eng, pids, draft_model=trained, gamma=gamma)
            g, _, ids = pack(outs, stats, total, rows, tok)
            g["match_greedy"] = ids == greedy["ids"]
            g["gamma"] = gamma
            base_t = results()["grade-fp32-16"]["value"]["total_s"]
            g["speedup"] = round(base_t / g["total_s"], 3)
            log(f"gamma {gamma} format {g['format']} all {g['all']} stopped {g['stopped']} "
                f"mean_new {g['mean_new']} total_s {g['total_s']} accept_rate {g['accept_rate']} "
                f"match_greedy {g['match_greedy']} speedup {g['speedup']} "
                f"proposed {g['proposed']} accepted {g['accepted']} "
                f"mean_draft_ms {g['mean_draft_ms']} mean_verify_ms {g['mean_verify_ms']} "
                f"verify_calls {g['verify_calls']}")
            return g
        return run

    for g in (1, 2, 4, 8):
        cached(f"spec-trained-g{g}-16", one_gamma(g))

    def ngram(log):
        outs, stats, total = run_spec(eng, pids, ngram_n=2, gamma=4)
        g, _, ids = pack(outs, stats, total, rows, tok)
        g["match_greedy"] = ids == greedy["ids"]
        base_t = results()["grade-fp32-16"]["value"]["total_s"]
        g["speedup"] = round(base_t / g["total_s"], 3)
        log(f"ngram2 format {g['format']} all {g['all']} stopped {g['stopped']} "
            f"mean_new {g['mean_new']} total_s {g['total_s']} accept_rate {g['accept_rate']} "
            f"match_greedy {g['match_greedy']} speedup {g['speedup']} ngram_hits {g['ngram_hits']}")
        return g

    cached("spec-ngram2-16", ngram)
    drop(trained, eng, model)


if __name__ == "__main__":
    main()

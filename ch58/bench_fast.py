"""Baseline, prefix-cache, and quantised-KV measurements on the first 16 notes."""
import time
from ch58.common import *
from serve.scratch_server.engine import ScratchEngine, generate_kv
from serve.scratch_server.int8_pool import make_pool
from serve.scratch_server.prefix import PrefixCache, common_prefix_len
from serve.scratch_server.spec import generate_kv_prefix, warm_prefix, generate_spec, make_layer_draft


def attach_pool(engine, kind):
    engine.pool = make_pool(kind, engine.layers, engine.heads, engine.dim, BLOCK_SIZE, N_BLOCKS)
    return engine


def run_generate(engine, pids, fn, **kw):
    outs, stats = [], []
    t0 = time.perf_counter()
    for ids in pids:
        new, stopped, st = fn(engine, ids, max_new=MAX_NEW, **kw)
        outs.append((new, stopped, st))
        stats.append(st)
    total = time.perf_counter() - t0
    return outs, stats, total


def pack(outs, stats, total, rows, tok):
    decoded = [decode_out(tok, o[0], o[1]) for o in outs]
    g = grade_outs(decoded, rows)
    g["total_s"] = round(total, 4)
    g["mean_ttft_s"] = round(sum(s["ttft_s"] for s in stats) / len(stats), 4)
    g["mean_prefill_ms"] = round(sum(s["prefill_ms"] for s in stats) / len(stats), 4)
    g["mean_decode_ms"] = round(sum(s.get("decode_ms_mean", 0.0) for s in stats) / len(stats), 4)
    g["n"] = len(outs)
    if stats and "prefix_hit" in stats[0]:
        g["mean_prefix_hit"] = round(sum(s["prefix_hit"] for s in stats) / len(stats), 2)
        g["mean_suffix_tokens"] = round(sum(s["suffix_prefill_tokens"] for s in stats) / len(stats), 2)
    if stats and "accept_rate" in stats[0]:
        prop = sum(s["proposed"] for s in stats)
        acc = sum(s["accepted"] for s in stats)
        g["accept_rate"] = round(acc / prop, 4) if prop else 0.0
        g["proposed"] = prop
        g["accepted"] = acc
        g["mean_draft_ms"] = round(sum(s["mean_draft_ms"] for s in stats) / len(stats), 4)
        g["mean_verify_ms"] = round(sum(s["mean_verify_ms"] for s in stats) / len(stats), 4)
        g["verify_calls"] = sum(s["verify_calls"] for s in stats)
    return g, decoded


def tokens_match(a, b):
    return [x[0] for x in a] == [x[0] for x in b]


def main():
    model, tok = load_merged_scribe()
    rows = notes()
    pids = prompts_for(tok, rows)
    plen = common_prefix_len(pids)

    def ident(log):
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
        # short identity on the first 3 notes, max_new=16
        short = pids[:3]
        base = [generate_kv(eng, ids, max_new=16) for ids in short]
        cache = PrefixCache()
        warm_prefix(eng, pids[0][:plen], cache)
        pref = [generate_kv_prefix(eng, ids, cache, max_new=16) for ids in short]
        match_prefix = [a[0] for a in base] == [b[0] for b in pref]
        log(f"prefix_identity_3x16 {match_prefix} shared_prefix {plen}")
        draft = make_layer_draft(model, DRAFT_LAYERS)
        spec = [generate_spec(eng, ids, draft_model=draft, gamma=4, max_new=16) for ids in short]
        match_spec = [a[0] for a in base] == [b[0] for b in spec]
        rates = [s[2]["accept_rate"] for s in spec]
        log(f"spec_identity_3x16 {match_spec} accept_rates {[round(r,3) for r in rates]}")
        drop(draft, eng)
        return {
            "prefix_identity": match_prefix,
            "spec_identity": match_spec,
            "shared_prefix": plen,
            "spec_accept_rates": rates,
        }

    ident_v = cached("identity-3x16", ident)
    print("identity", ident_v)

    def baseline(log):
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
        # warmup
        generate_kv(eng, pids[0], max_new=8)
        outs, stats, total = run_generate(eng, pids, generate_kv)
        g, _ = pack(outs, stats, total, rows, tok)
        log(f"fp32 format {g['format']} all {g['all']} stopped {g['stopped']} "
            f"mean_new {g['mean_new']} total_s {g['total_s']} mean_ttft_s {g['mean_ttft_s']} "
            f"mean_prefill_ms {g['mean_prefill_ms']} mean_decode_ms {g['mean_decode_ms']}")
        drop(eng)
        return g

    cached("grade-fp32-16", baseline)

    def prefix(log):
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
        cache = PrefixCache()
        t_w = time.perf_counter()
        warm_prefix(eng, pids[0][:plen], cache)
        warm_s = time.perf_counter() - t_w
        generate_kv_prefix(eng, pids[0], cache, max_new=8)
        outs, stats, total = run_generate(eng, pids, lambda e, i, max_new=72: generate_kv_prefix(e, i, cache, max_new=max_new))
        g, decoded = pack(outs, stats, total, rows, tok)
        # match against a fresh fp32 run's tokens? compare prefill times to cached baseline
        base = results()["grade-fp32-16"]["value"]
        g["warm_s"] = round(warm_s, 4)
        g["prefill_speedup"] = round(base["mean_prefill_ms"] / g["mean_prefill_ms"], 3) if g["mean_prefill_ms"] else None
        g["shared_prefix"] = plen
        log(f"prefix format {g['format']} all {g['all']} stopped {g['stopped']} "
            f"mean_new {g['mean_new']} total_s {g['total_s']} mean_ttft_s {g['mean_ttft_s']} "
            f"mean_prefill_ms {g['mean_prefill_ms']} mean_decode_ms {g['mean_decode_ms']} "
            f"mean_prefix_hit {g['mean_prefix_hit']} mean_suffix_tokens {g['mean_suffix_tokens']} "
            f"prefill_speedup {g['prefill_speedup']} warm_s {g['warm_s']}")
        drop(eng)
        return g

    cached("grade-prefix-16", prefix)

    def quant(kind):
        def run(log):
            eng = attach_pool(ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS), kind)
            generate_kv(eng, pids[0], max_new=8)
            outs, stats, total = run_generate(eng, pids, generate_kv)
            g, _ = pack(outs, stats, total, rows, tok)
            g["block_bytes"] = eng.pool.block_bytes()
            g["reserved_bytes"] = eng.pool.bytes_reserved()
            log(f"{kind} format {g['format']} all {g['all']} stopped {g['stopped']} "
                f"mean_new {g['mean_new']} total_s {g['total_s']} mean_ttft_s {g['mean_ttft_s']} "
                f"mean_prefill_ms {g['mean_prefill_ms']} mean_decode_ms {g['mean_decode_ms']} "
                f"block_bytes {g['block_bytes']} reserved_bytes {g['reserved_bytes']}")
            drop(eng)
            return g
        return run

    cached("grade-fp16-16", quant("fp16"))
    cached("grade-int8-16", quant("int8"))
    drop(model)


if __name__ == "__main__":
    main()

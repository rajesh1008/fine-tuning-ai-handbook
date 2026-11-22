"""Deliberate failure: accept every draft token and ignore the target check."""
import time
from ch58.common import *
from ch58.train_draft import load_trained_draft
from serve.scratch_server.engine import ScratchEngine, generate_kv
from serve.scratch_server.spec import generate_spec


def pack(outs, stats, total, rows, tok, reserved):
    decoded = [decode_out(tok, o[0], o[1]) for o in outs]
    g = grade_outs(decoded, rows)
    g["total_s"] = round(total, 4)
    prop = sum(s["proposed"] for s in stats)
    acc = sum(s["accepted"] for s in stats)
    g["accept_rate"] = round(acc / prop, 4) if prop else 0.0
    g["proposed"] = prop
    g["accepted"] = acc
    g["reserved_bytes"] = reserved
    g["tokens_per_s"] = round(sum(s["n_new"] for s in stats) / total, 4) if total else 0.0
    # a short leak/sample of first outputs
    g["sample0"] = decoded[0][0][:180]
    g["sample1"] = decoded[1][0][:180]
    return g


def main():
    model, tok = load_merged_scribe()
    rows = notes()
    pids = prompts_for(tok, rows)
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
    draft = load_trained_draft(model)
    generate_spec(eng, pids[0], draft_model=draft, gamma=4, max_new=8)

    def run(tag, inject):
        def fn(log):
            outs, stats = [], []
            t0 = time.perf_counter()
            for ids in pids:
                o = generate_spec(eng, ids, draft_model=draft, gamma=4, inject=inject)
                outs.append(o)
                stats.append(o[2])
            total = time.perf_counter() - t0
            reserved = eng.pool.bytes_reserved()
            g = pack(outs, stats, total, rows, tok, reserved)
            log(f"{tag} format {g['format']} all {g['all']} stopped {g['stopped']} "
                f"mean_new {g['mean_new']} total_s {g['total_s']} accept_rate {g['accept_rate']} "
                f"tokens_per_s {g['tokens_per_s']} reserved_bytes {g['reserved_bytes']}")
            log(f"{tag}_sample0 {g['sample0']!r}")
            return g
        return fn

    cached("inject-honest", run("honest", "none"))
    cached("inject-accept-all", run("accept_all", "accept_all"))
    drop(draft, eng, model)


if __name__ == "__main__":
    main()

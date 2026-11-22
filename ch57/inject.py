"""Deliberate failure: swap two requests' KV page tables mid-decode."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch57.common import *
from serve.scratch_server.engine import ScratchEngine, generate_kv
from serve.scratch_server.scheduler import run_continuous, summarise

def main():
    model, tok = load_merged_scribe()
    rows = eval_rows()[:16]
    prompts = [prompt_ids(tok, e) for e in rows]

    def honest(log):
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=2048, inject="none")
        done, makespan = run_continuous(eng, prompts, max_new=MAX_NEW, max_batch=4, arrival_s=0.0)
        outs = [decode_out(tok, st.output_ids, st.output_ids[-1] == tok.eos_token_id)
                for st in sorted(done, key=lambda s: int(s.rid))]
        s = grade_outs(outs, rows)
        sm = summarise(done, makespan, tok.eos_token_id)
        bytes_used = eng.pool.bytes_reserved()
        log(f"honest format {s['format']} all {s['all']} stopped {s['stopped']} "
            f"mean_new {s['mean_new']} makespan {sm['makespan_s']:.3f}s "
            f"tok_s {sm['tokens_per_s']:.2f} reserved_bytes {bytes_used}")
        return {"format": s["format"], "all": s["all"], "stopped": s["stopped"],
                "mean_new": s["mean_new"], "makespan_s": sm["makespan_s"],
                "tokens_per_s": sm["tokens_per_s"], "reserved_bytes": bytes_used}

    def swapped(log):
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=2048, inject="swap_pages")
        done, makespan = run_continuous(eng, prompts, max_new=MAX_NEW, max_batch=4, arrival_s=0.0)
        outs = [decode_out(tok, st.output_ids, st.output_ids[-1] == tok.eos_token_id)
                for st in sorted(done, key=lambda s: int(s.rid))]
        s = grade_outs(outs, rows)
        sm = summarise(done, makespan, tok.eos_token_id)
        bytes_used = eng.pool.bytes_reserved()
        log(f"swap_pages format {s['format']} all {s['all']} stopped {s['stopped']} "
            f"mean_new {s['mean_new']} makespan {sm['makespan_s']:.3f}s "
            f"tok_s {sm['tokens_per_s']:.2f} reserved_bytes {bytes_used}")
        # show a short snippet of the first two swapped outputs
        if outs:
            log(f"swap_out0 {outs[0][0][:120]!r}")
            if len(outs) > 1:
                log(f"swap_out1 {outs[1][0][:120]!r}")
        return {"format": s["format"], "all": s["all"], "stopped": s["stopped"],
                "mean_new": s["mean_new"], "makespan_s": sm["makespan_s"],
                "tokens_per_s": sm["tokens_per_s"], "reserved_bytes": bytes_used}

    cached("inject-honest", honest)
    cached("inject-swap", swapped)
    drop(model)

if __name__ == "__main__":
    main()

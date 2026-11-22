"""Compare static batching to continuous batching under a staggered arrival pattern."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch57.common import *
from serve.scratch_server.engine import ScratchEngine
from serve.scratch_server.scheduler import run_continuous, run_static, summarise

def main():
    model, tok = load_merged_scribe()
    rows = eval_rows()[:16]
    prompts = [prompt_ids(tok, e) for e in rows]
    # Stagger arrivals so a static batch of 4 must wait, while continuous can start early.
    arrival = 0.05

    def run_one(log, name, fn, **kw):
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=2048)
        done, makespan = fn(eng, prompts, max_new=MAX_NEW, **kw)
        sm = summarise(done, makespan, tok.eos_token_id)
        # SOAP on these 16
        outs = [decode_out(tok, st.output_ids, st.output_ids[-1] == tok.eos_token_id) for st in
                sorted(done, key=lambda s: int(s.rid))]
        s = grade_outs(outs, rows)
        log(f"{name} makespan {sm['makespan_s']:.3f}s mean_lat {sm['mean_latency_s']:.3f}s "
            f"p95 {sm['p95_latency_s']:.3f}s ttft {sm['mean_ttft_s']:.3f}s "
            f"notes_s {sm['notes_per_s']:.3f} tok_s {sm['tokens_per_s']:.2f} "
            f"format {s['format']} all {s['all']} stopped {s['stopped']} "
            f"mean_new {s['mean_new']} oom {sm['oom']}")
        return {**sm, "format": s["format"], "all": s["all"], "stopped": s["stopped"],
                "mean_new_grade": s["mean_new"]}

    def static(log):
        return run_one(log, "static", run_static, batch_size=4, arrival_s=arrival)
    def cont(log):
        return run_one(log, "continuous", run_continuous, max_batch=4, arrival_s=arrival)
    def burst_static(log):
        return run_one(log, "static_burst", run_static, batch_size=4, arrival_s=0.0)
    def burst_cont(log):
        return run_one(log, "continuous_burst", run_continuous, max_batch=4, arrival_s=0.0)

    cached("sched-static-stagger", static)
    cached("sched-cont-stagger", cont)
    cached("sched-static-burst", burst_static)
    cached("sched-cont-burst", burst_cont)
    drop(model)

if __name__ == "__main__":
    main()

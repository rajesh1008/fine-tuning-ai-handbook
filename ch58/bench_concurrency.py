"""Throughput against concurrency on the teaching scheduler (CPU, 16 notes, burst)."""
from ch58.common import *
from serve.scratch_server.engine import ScratchEngine
from serve.scratch_server.scheduler import run_continuous, summarise


def main():
    model, tok = load_merged_scribe()
    rows = notes()
    pids = prompts_for(tok, rows)
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)

    def run(log):
        rows_out = []
        for b in (1, 2, 4, 8, 16):
            done, makespan = run_continuous(eng, pids, max_new=MAX_NEW, max_batch=b, arrival_s=0.0)
            sm = summarise(done, makespan, eng.eos)
            # grade texts
            decoded = []
            for st in done:
                text = tok.decode(st.output_ids, skip_special_tokens=True)
                decoded.append((text, len(st.output_ids), st.last_tok == eng.eos))
            # summarise may use different key names; also grade
            # map back to original row order via rid if present
            # run_continuous likely preserves order in `done` by completion, not arrival.
            # Grade against rows by st.rid if numeric, else skip strict grade here.
            rec = {
                "concurrency": b,
                "makespan_s": round(sm.get("makespan_s", makespan), 4),
                "mean_latency_s": round(sm.get("mean_latency_s", sm.get("mean_lat", 0)), 4),
                "mean_ttft_s": round(sm.get("mean_ttft_s", sm.get("mean_ttft", 0)), 4),
                "notes_per_s": round(sm.get("notes_per_s", len(done) / makespan), 4),
                "tokens_per_s": round(sm.get("tokens_per_s", sum(len(st.output_ids) for st in done) / makespan), 4),
                "p95_latency_s": round(sm.get("p95_latency_s", sm.get("p95_lat", 0)), 4),
                "mean_new": round(sum(len(st.output_ids) for st in done) / len(done), 2),
                "oom": sm.get("oom", 0),
            }
            # try format grade if we can align
            try:
                order = sorted(done, key=lambda s: int(s.rid) if str(s.rid).isdigit() else 0)
                if len(order) == len(rows):
                    dec = [decode_out(tok, st.output_ids, st.last_tok == eng.eos) for st in order]
                    g = grade_outs(dec, rows)
                    rec["format"] = g["format"]
                    rec["all"] = g["all"]
                    rec["stopped"] = g["stopped"]
            except Exception as e:
                rec["grade_error"] = str(e)
            log(f"concurrency {b} makespan_s {rec['makespan_s']} mean_latency_s {rec['mean_latency_s']} "
                f"mean_ttft_s {rec['mean_ttft_s']} notes_per_s {rec['notes_per_s']} "
                f"tokens_per_s {rec['tokens_per_s']} mean_new {rec['mean_new']} "
                f"format {rec.get('format')} all {rec.get('all')} oom {rec['oom']}")
            rows_out.append(rec)
        return rows_out

    cached("throughput-vs-concurrency", run)
    drop(eng, model)


if __name__ == "__main__":
    main()

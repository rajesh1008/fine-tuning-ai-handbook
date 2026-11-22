"""Static and continuous-batching schedulers for the teaching server."""
from __future__ import annotations
import time
from .engine import ReqState, ScratchEngine

# [listing: sched-tick]
def admit(engine, waiting, running, max_batch):
    """Move waiters into the running set while blocks and slots remain."""
    while waiting and len(running) < max_batch:
        st = waiting[0]
        started = engine.start(st.input_ids)
        if started is None:
            break
        tok, blocks, n, prefill_ms, _ = started
        waiting.pop(0)
        st.block_ids, st.n_cached, st.last_tok = blocks, n, tok
        st.output_ids = [tok]
        st.t_first = time.perf_counter()
        st.prefill_ms = prefill_ms
        running.append(st)
    return waiting, running
# [/listing]


def _finish(engine, st, eos, now):
    st.t_done = now
    stopped = st.last_tok == eos
    engine.release(st.block_ids)
    st.block_ids = []
    return stopped


def run_continuous(engine, prompts, max_new=72, max_batch=4, arrival_s=0.0):
    """Serve prompts with continuous batching. arrival_s is the gap between arrivals."""
    t_origin = time.perf_counter()
    waiting, running, done = [], [], []
    pending = []
    for i, ids in enumerate(prompts):
        pending.append(ReqState(str(i), ids, max_new, t_origin + i * arrival_s))
    # attach prefill_ms slot
    for st in pending:
        st.prefill_ms = None
    while pending or waiting or running:
        now = time.perf_counter()
        while pending and pending[0].t_arrive <= now:
            waiting.append(pending.pop(0))
        if not running and not waiting and pending:
            # sleep until the next arrival rather than busy-spin too hard
            time.sleep(max(0.0, pending[0].t_arrive - time.perf_counter()))
            continue
        waiting, running = admit(engine, waiting, running, max_batch)
        if not running:
            if pending:
                time.sleep(max(0.0, pending[0].t_arrive - time.perf_counter()))
                continue
            break
        # grow pages for the next token
        survivors = []
        for st in running:
            grown = engine.grow(st.block_ids, st.n_cached + 1, st.n_cached + 1)
            if grown is None:
                _finish(engine, st, engine.eos, time.perf_counter())
                st.oom = True
                done.append(st)
            else:
                st.block_ids = grown
                survivors.append(st)
        running = survivors
        if not running:
            continue
        nxt, ms, _ = engine.decode_batch(running)
        now = time.perf_counter()
        still = []
        for tok, st in zip(nxt, running):
            st.n_cached += 1
            st.last_tok = int(tok)
            st.output_ids.append(st.last_tok)
            if st.stopped(engine.eos):
                _finish(engine, st, engine.eos, now)
                st.oom = False
                done.append(st)
            else:
                still.append(st)
        running = still
    makespan = time.perf_counter() - t_origin
    return done, makespan


def run_static(engine, prompts, max_new=72, batch_size=4, arrival_s=0.0):
    """Wait until a full batch is present (or the queue ends), then run it to completion."""
    t_origin = time.perf_counter()
    pending = [ReqState(str(i), ids, max_new, t_origin + i * arrival_s) for i, ids in enumerate(prompts)]
    for st in pending:
        st.prefill_ms = None
        st.oom = False
    done = []
    i = 0
    while i < len(pending):
        # wait until the last member of this batch has arrived (or the end)
        chunk = pending[i:i + batch_size]
        last_arr = chunk[-1].t_arrive
        delay = last_arr - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        waiting, running = list(chunk), []
        waiting, running = admit(engine, waiting, running, max_batch=len(chunk))
        # any not admitted (OOM) finish immediately
        for st in waiting:
            st.t_done = time.perf_counter()
            st.oom = True
            done.append(st)
        while running:
            survivors = []
            for st in running:
                grown = engine.grow(st.block_ids, st.n_cached + 1, st.n_cached + 1)
                if grown is None:
                    _finish(engine, st, engine.eos, time.perf_counter())
                    st.oom = True
                    done.append(st)
                else:
                    st.block_ids = grown
                    survivors.append(st)
            running = survivors
            if not running:
                break
            nxt, ms, _ = engine.decode_batch(running)
            now = time.perf_counter()
            still = []
            for tok, st in zip(nxt, running):
                st.n_cached += 1
                st.last_tok = int(tok)
                st.output_ids.append(st.last_tok)
                if st.stopped(engine.eos):
                    _finish(engine, st, engine.eos, now)
                    st.oom = False
                    done.append(st)
                else:
                    still.append(st)
            running = still
        i += batch_size
    makespan = time.perf_counter() - t_origin
    return done, makespan


def summarise(done, makespan, eos):
    n = len(done)
    def dur(st, attr):
        return getattr(st, attr) - st.t_arrive if getattr(st, attr) else None
    ttft = [st.t_first - st.t_arrive for st in done if st.t_first]
    lat = [st.t_done - st.t_arrive for st in done if st.t_done]
    tokens = sum(len(st.output_ids) for st in done)
    stopped = sum(1 for st in done if st.output_ids and st.output_ids[-1] == eos) / max(n, 1)
    return {
        "n": n,
        "makespan_s": makespan,
        "notes_per_s": n / makespan if makespan else 0,
        "tokens_per_s": tokens / makespan if makespan else 0,
        "mean_ttft_s": sum(ttft) / max(len(ttft), 1),
        "mean_latency_s": sum(lat) / max(len(lat), 1),
        "p95_latency_s": sorted(lat)[max(int(0.95 * (len(lat) - 1)), 0)] if lat else 0,
        "mean_new": tokens / max(n, 1),
        "stop_rate": stopped,
        "oom": sum(1 for st in done if getattr(st, "oom", False)),
    }

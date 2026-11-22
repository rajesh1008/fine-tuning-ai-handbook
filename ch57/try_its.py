"""Try-its: OpenAI endpoint (stream and not), multi-model memory, cost estimate vs measured."""
import sys, os, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch57.common import *
from ch57.cost_calculator import estimate, flops_prefill, flops_decode, machine_cost
from serve.scratch_server.engine import ScratchEngine, generate_kv
from serve.scratch_server.app import build_app

def rss_bytes():
    # VmRSS from /proc
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def main():
    model, tok = load_merged_scribe()
    rows = eval_rows()
    engine = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=1024)

    def api_roundtrip(log):
        from fastapi.testclient import TestClient
        app = build_app(engine, default_model="juno-scribe")
        client = TestClient(app)
        models = client.get("/v1/models").json()
        log(f"models {models}")
        e = rows[0]
        msgs = scribe.messages(e, False)
        t0 = time.perf_counter()
        r = client.post("/v1/chat/completions", json={
            "model": "juno-scribe",
            "messages": msgs,
            "max_tokens": MAX_NEW,
            "stream": False,
            "temperature": 0,
        })
        wait_s = time.perf_counter() - t0
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        g = scribe.grade(text, e["record"])
        usage = body["usage"]
        log(f"api status {r.status_code} wait_s {wait_s:.3f} format {g['format']} "
            f"finish {body['choices'][0]['finish_reason']} "
            f"prompt_tokens {usage['prompt_tokens']} completion_tokens {usage['completion_tokens']}")
        # stream: TestClient.post buffers the body; client.stream yields as the engine produces tokens.
        t1 = time.perf_counter()
        t_first = None
        n_chunks = 0
        acc = []
        with client.stream("POST", "/v1/chat/completions", json={
            "model": "juno-scribe",
            "messages": msgs,
            "max_tokens": MAX_NEW,
            "stream": True,
            "temperature": 0,
        }) as rs:
            status = rs.status_code
            for line in rs.iter_lines():
                if t_first is None:
                    t_first = time.perf_counter() - t1
                if not line:
                    continue
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload.strip() == "[DONE]":
                        break
                    n_chunks += 1
                    try:
                        obj = json.loads(payload)
                        delta = obj["choices"][0].get("delta", {})
                        if "content" in delta:
                            acc.append(delta["content"])
                    except Exception:
                        pass
        stream_total = time.perf_counter() - t1
        log(f"stream status {status} ttft_s {t_first:.3f} total_s {stream_total:.3f} "
            f"chunks {n_chunks} text_len {len(''.join(acc))}")
        # dump a compact non-stream body (no huge text)
        card = {k: body[k] for k in ("object", "model") if k in body}
        card["finish_reason"] = body["choices"][0]["finish_reason"]
        card["usage"] = usage
        log(f"api_card {json.dumps(card)}")
        return {
            "status": r.status_code,
            "wait_s": wait_s,
            "format": g["format"],
            "finish": body["choices"][0]["finish_reason"],
            "usage": usage,
            "stream_status": status,
            "stream_ttft_s": t_first,
            "stream_total_s": stream_total,
            "stream_chunks": n_chunks,
        }

    cached("try-api", api_roundtrip)

    def multi_model(log):
        rss0 = rss_bytes()
        # A second logical name sharing the same engine (no extra weights).
        shared = {"rss_bytes": rss0, "weight_bytes": PARAMS * 4, "copies": 1}
        # A second weight copy (Tone-shaped placeholder: the same merge, a second state dict).
        clone, _tok = load_merged_scribe()
        rss1 = rss_bytes()
        log(f"rss_one_copy {rss0} rss_two_copies {rss1} delta {rss1-rss0} "
            f"weight_bytes {PARAMS*4} kv_bytes_per_token {kv_bytes_per_token()}")
        del clone
        gc.collect()
        rss2 = rss_bytes()
        log(f"rss_after_drop {rss2}")
        return {"rss_one": rss0, "rss_two": rss1, "delta": rss1 - rss0,
                "weight_bytes": PARAMS * 4, "rss_after_drop": rss2}

    cached("try-multimodel", multi_model)

    def cost_vs_measured(log):
        r = results()
        kv = r["grade-kv"]["value"]
        pre_ms = kv["mean_prefill_ms"]
        # per-token prefill: mean prefill / mean prompt length
        # measure mean prompt length
        lens = [len(prompt_ids(tok, e)) for e in rows]
        mean_p = sum(lens) / len(lens)
        pre_per = pre_ms / mean_p
        dec_ms = kv["mean_decode_ms"]
        est = estimate(mean_p, kv["mean_new"], pre_per, dec_ms, batch=1)
        measured_per = kv["total_s"] / kv["n"]
        fp = flops_prefill(PARAMS, mean_p, N_LAYERS, HIDDEN)
        fd = flops_decode(PARAMS, kv["mean_new"])
        cpu_cost = machine_cost(kv["total_s"], usd_per_hour=0.08)
        log(f"mean_prompt_tokens {mean_p:.1f} prefill_ms_per_tok {pre_per:.4f} "
            f"decode_ms_per_tok {dec_ms:.3f}")
        log(f"estimate_total_s {est['total_s']:.4f} measured_per_note_s {measured_per:.4f} "
            f"ratio {est['total_s']/measured_per:.3f}")
        log(f"flops_prefill {fp:.0f} flops_decode {fd:.0f} "
            f"cpu_usd_64notes {cpu_cost:.6f} usd_per_hour 0.08 (illustrative)")
        return {
            "mean_prompt_tokens": mean_p,
            "prefill_ms_per_tok": pre_per,
            "decode_ms_per_tok": dec_ms,
            "estimate_total_s": est["total_s"],
            "measured_per_note_s": measured_per,
            "ratio": est["total_s"] / measured_per if measured_per else 0,
            "flops_prefill": fp,
            "flops_decode": fd,
            "cpu_usd_64notes": cpu_cost,
            "usd_per_hour": 0.08,
        }

    cached("try-cost", cost_vs_measured)
    drop(model, engine)

if __name__ == "__main__":
    main()

"""Latency and RSS with 1, 8 and 32 resident adapters; offline vs online; FastAPI."""
import time, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch59.common import *
from fastapi.testclient import TestClient
from serve.vllm_multilora.app import build_app
from serve.gateway.cache import ResponseCache


def _mixed_jobs(tok, n_scribe=8, n_tone=8):
    jobs = []
    for row in notes(n_scribe):
        jobs.append(("scribe", prompt_ids(tok, row), row, "scribe"))
    for row in unique_tone("test")[:n_tone]:
        jobs.append(("tone", tone_prompt_ids(tok, row), row, "tone"))
    return jobs


def _run_jobs(engine, tok, jobs, name_fn, log, label):
    """Run jobs, switching to name_fn(job) each time."""
    rows_s, outs_s = [], []
    rows_t, grades_t = [], []
    switches, walls = [], []
    t0 = time.perf_counter()
    for adapter_true, ids, row, kind in jobs:
        name = name_fn(adapter_true)
        t1 = time.perf_counter()
        text, n_new, stopped, stats, sw = gen_adapter(engine, tok, name, ids)
        walls.append(time.perf_counter() - t1)
        switches.append(sw)
        if kind == "scribe":
            rows_s.append(row)
            outs_s.append((text, n_new, stopped))
        else:
            rows_t.append(row)
            grades_t.append(grade_tone(text, row))
    wall = time.perf_counter() - t0
    sg = grade_outs(outs_s, rows_s) if rows_s else {}
    tg = summarise_tone(grades_t) if grades_t else {}
    rec = {
        "n": len(jobs),
        "wall_s": round(wall, 4),
        "mean_latency_s": round(sum(walls) / len(walls), 4),
        "p50_latency_s": round(sorted(walls)[len(walls)//2], 4),
        "p95_latency_s": round(sorted(walls)[max(0, int(0.95 * len(walls)) - 1)], 4),
        "mean_switch_s": round(sum(switches) / len(switches), 6),
        "scribe": sg, "tone": tg,
        "notes_per_hour": round(3600.0 * len(jobs) / wall, 1) if wall else None,
    }
    log(f"{label} n {rec['n']} mean_latency_s {rec['mean_latency_s']} "
        f"mean_switch_s {rec['mean_switch_s']} wall_s {rec['wall_s']} "
        f"scribe_format {sg.get('format')} scribe_all {sg.get('all')} "
        f"tone_ok {tg.get('ok')} rss {rss_bytes()}")
    rec["rss_bytes"] = rss_bytes()
    return rec


def scale(log):
    """1, 8 and 32 materialised adapters on one base; quality stays on the two real experts."""
    rows = {}
    jobs_spec = None
    for n in (1, 8, 32):
        extra = max(0, n - 2)  # scribe + tone already present; add clones to reach n real tensors
        # For n=1 we want only scribe resident. load_bank always loads scribe+tone if both exist.
        bank = load_bank(extra_clones=extra, include_base=False)
        # If n==1, drop tone from the live set by not switching to it; still two tensors.
        # Honest n=1: only scribe registered. Rebuild a one-adapter bank.
        if n == 1:
            drop(bank)
            model, tok = sft.load(BASE)
            if hasattr(tok, "clean_up_tokenization_spaces"):
                tok.clean_up_tokenization_spaces = False
            bank = AdapterBank(model, tok)
            bank.register_from_dir("scribe", SCRIBE_ART, wrap=True)
            bank.set_adapter("scribe")
        log(f"n={n} resident {bank.n_adapters()} resident_bytes {bank.resident_bytes()} rss {rss_bytes()}")
        eng = make_engine(bank)
        jobs = _mixed_jobs(bank.tok, n_scribe=8, n_tone=8 if "tone" in bank.adapters else 0)
        # Route each job to its expert if present, else to scribe (n=1 case).
        def name_fn(true, _bank=bank):
            return true if true in _bank.adapters else "scribe"
        rec = _run_jobs(eng, bank.tok, jobs, name_fn, log, f"n{n}")
        rec.update({
            "n_adapters": bank.n_adapters(),
            "resident_bytes": bank.resident_bytes(),
            "adapter_names_head": bank.names()[:8],
            "weight_bytes": PARAMS * 4,
            "merged_envelope_bytes": n * PARAMS * 4,
            "base_plus_adapters_bytes": PARAMS * 4 + bank.resident_bytes(),
        })
        log(f"n{n} envelope_merged {rec['merged_envelope_bytes']} "
            f"base_plus_adapters {rec['base_plus_adapters_bytes']}")
        rows[str(n)] = rec
        drop(eng, bank)
    return {"by_n": rows}


def hot_swap(log):
    """Resident set_adapter vs a cold reload of the same tensors from disk."""
    bank = load_bank(include_base=False)
    eng = make_engine(bank)
    ids_s = prompt_ids(bank.tok, notes()[0])
    ids_t = tone_prompt_ids(bank.tok, unique_tone("test")[0])
    # Warm both once.
    gen_adapter(eng, bank.tok, "scribe", ids_s, max_new=8)
    gen_adapter(eng, bank.tok, "tone", ids_t, max_new=8)
    resident = []
    for _ in range(20):
        t0 = time.perf_counter()
        bank.set_adapter("scribe")
        a = time.perf_counter() - t0
        t0 = time.perf_counter()
        bank.set_adapter("tone")
        b = time.perf_counter() - t0
        resident.append(a)
        resident.append(b)
    from safetensors.torch import load_file
    from serve.vllm_multilora.bank import lora_modules
    import json as _json
    cold = []
    for path, name in ((SCRIBE_ART, "scribe"), (TONE_ART, "tone")) * 10:
        state = load_file(str(path / "adapter_model.safetensors"))
        cfg = _json.loads((path / "adapter_config.json").read_text())
        scale = float(cfg.get("lora_scale") or (float(cfg["lora_alpha"]) / int(cfg["r"])))
        t0 = time.perf_counter()
        with torch.no_grad():
            owned = dict(bank.model.named_parameters())
            for k, v in state.items():
                owned[k].copy_(v.to(owned[k].device, dtype=owned[k].dtype))
            for _n, mod in lora_modules(bank.model):
                mod.scale = scale
                mod.merged = False
        dt = time.perf_counter() - t0
        bank.active = name
        cold.append(dt)
    rec = {
        "resident_mean_s": round(sum(resident) / len(resident), 6),
        "resident_n": len(resident),
        "cold_mean_s": round(sum(cold) / len(cold), 6),
        "cold_n": len(cold),
        "ratio": round((sum(cold) / len(cold)) / max(sum(resident) / len(resident), 1e-9), 3),
        "adapter_bytes": bank.adapters["scribe"]["bytes"],
    }
    log(f"resident_mean_s {rec['resident_mean_s']} cold_mean_s {rec['cold_mean_s']} "
        f"ratio {rec['ratio']} adapter_bytes {rec['adapter_bytes']}")
    drop(eng, bank)
    return rec


def offline_online(log):
    """Offline batch of 16 SOAP notes vs online one-at-a-time, same unmerged Scribe."""
    bank = load_bank(include_base=False)
    eng = make_engine(bank)
    rows = notes()
    # Offline: all notes, no inter-request idle, report throughput.
    t0 = time.perf_counter()
    outs = []
    ttf = []
    for row in rows:
        ids = prompt_ids(bank.tok, row)
        text, n_new, stopped, stats, sw = gen_adapter(eng, bank.tok, "scribe", ids)
        outs.append((text, n_new, stopped))
        ttf.append(stats.get("ttft_s") or stats.get("prefill_s") or 0.0)
    off_wall = time.perf_counter() - t0
    off = grade_outs(outs, rows)
    off.update({"wall_s": round(off_wall, 4),
                "notes_per_s": round(len(rows) / off_wall, 4),
                "notes_per_hour": round(3600.0 * len(rows) / off_wall, 1),
                "mean_ttft_s": round(sum(ttf) / len(ttf), 4)})
    log(f"offline format {off['format']} all {off['all']} wall_s {off['wall_s']} "
        f"notes_per_hour {off['notes_per_hour']} mean_ttft_s {off['mean_ttft_s']}")
    drop(eng, bank)
    return {"offline": off, "n": len(rows)}


def fastapi_bench(log):
    """OpenAI-compatible gateway in process: 8 Scribe + 8 Tone requests."""
    bank = load_bank(include_base=False)
    eng = make_engine(bank)
    app = build_app(eng, bank, cache=None, structured=True)
    client = TestClient(app)
    h = client.get("/health").json()
    log(f"health adapters {h.get('adapters')} n {h.get('n')}")
    times, payload = [], []
    # Scribe notes
    for row in notes(8):
        msgs = scribe.messages(row, False)
        t0 = time.perf_counter()
        r = client.post("/v1/chat/completions", json={
            "model": "scribe", "messages": msgs, "max_tokens": MAX_NEW})
        dt = time.perf_counter() - t0
        times.append(dt)
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        payload.append(("scribe", row, text, body, dt))
    for row in unique_tone("test")[:8]:
        msgs = tone_messages(row, False)
        t0 = time.perf_counter()
        r = client.post("/v1/chat/completions", json={
            "model": "tone", "messages": msgs, "max_tokens": MAX_NEW})
        dt = time.perf_counter() - t0
        times.append(dt)
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        payload.append(("tone", row, text, body, dt))
    s_rows = [p[1] for p in payload if p[0] == "scribe"]
    s_outs = [(p[2], p[3]["usage"].get("completion_tokens", 0),
               p[3]["choices"][0].get("finish_reason") == "stop") for p in payload if p[0] == "scribe"]
    t_grades = [grade_tone(p[2], p[1]) for p in payload if p[0] == "tone"]
    sg = grade_outs(s_outs, s_rows)
    tg = summarise_tone(t_grades)
    rec = {
        "health": h,
        "n": len(payload),
        "mean_latency_s": round(sum(times) / len(times), 4),
        "p50_latency_s": round(sorted(times)[len(times)//2], 4),
        "scribe": sg, "tone": tg,
        "structured_ok": round(
            sum(1 for p in payload if p[0] == "scribe" and (p[3].get("usage") or {}).get("structured_ok"))
            / max(sum(1 for p in payload if p[0] == "scribe"), 1), 3),
        "sample_scribe": payload[0][2][:160],
        "sample_tone": [p[2][:160] for p in payload if p[0] == "tone"][0],
    }
    log(f"fastapi mean_latency_s {rec['mean_latency_s']} scribe_format {sg['format']} "
        f"scribe_all {sg['all']} tone_ok {tg['ok']} structured_ok {rec['structured_ok']}")
    drop(eng, bank)
    return rec


def main():
    cached("scale-1-8-32", scale)
    cached("hot-swap", hot_swap)
    cached("offline-online", offline_online)
    cached("fastapi-bench", fastapi_bench)


if __name__ == "__main__":
    main()

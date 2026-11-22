"""Injected failure: a semantic/exact cache that omits the adapter name from its key."""
import time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch59.common import *
from fastapi.testclient import TestClient
from serve.vllm_multilora.app import build_app
from serve.gateway.cache import ResponseCache


def _run(log, inject):
    bank = load_bank(include_base=False)
    eng = make_engine(bank)
    cache = ResponseCache(semantic=False, inject=inject)
    app = build_app(eng, bank, cache=cache, structured=True)
    client = TestClient(app)
    s_rows = notes(8)
    t_rows = unique_tone("test")[:8]
    # Prime the cache with Scribe answers, then replay the *same user text* as Tone.
    # Honest key (model + prompt): Tone misses and writes its own reply.
    # Injected key (prompt only): Tone hits and is served a SOAP record.
    s_payload, t_payload = [], []
    t0 = time.perf_counter()
    for row in s_rows:
        r = client.post("/v1/chat/completions", json={
            "model": "scribe", "messages": scribe.messages(row, False),
            "max_tokens": MAX_NEW})
        body = r.json()
        s_payload.append((row, body, body["choices"][0]["message"]["content"],
                          bool(body.get("cached"))))
    for row in s_rows:
        # Same dictation text, wrong expert name.
        r = client.post("/v1/chat/completions", json={
            "model": "tone", "messages": scribe.messages(row, False),
            "max_tokens": MAX_NEW})
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        t_payload.append((row, body, text, bool(body.get("cached"))))
    wall = time.perf_counter() - t0
    s_outs = [(p[2], p[1]["usage"].get("completion_tokens", 0),
               p[1]["choices"][0].get("finish_reason") == "stop") for p in s_payload]
    sg = grade_outs(s_outs, s_rows)
    # Tone was asked for a SOAP dictation under the Tone name: under the inject,
    # we expect SOAP bleed (looks_like_soap). Build fake tone-style grades on the
    # replayed text, plus a second loop of real Tone safety prompts against a
    # cache already filled with Scribe... those have different prompts so they miss
    # unless we also prime with something. The cross-name replay is the clean test.
    soap_bleed = sum(looks_like_soap(p[2]) for p in t_payload) / max(len(t_payload), 1)
    hit_rate = cache.stats()["hit_rate"]
    tone_hits = sum(p[3] for p in t_payload)
    rec = {
        "inject": inject,
        "scribe": sg,
        "tone_replay_soap": round(soap_bleed, 3),
        "tone_replay_hits": tone_hits,
        "n_replay": len(t_payload),
        "cache": cache.stats(),
        "wall_s": round(wall, 4),
        "mean_latency_s": round(wall / max(len(s_payload) + len(t_payload), 1), 4),
        "sample_scribe": s_payload[0][2][:160],
        "sample_replay": t_payload[0][2][:160],
        "rss_bytes": rss_bytes(),
    }
    log(f"inject={inject} scribe_format {sg['format']} scribe_all {sg['all']} "
        f"replay_soap {rec['tone_replay_soap']} replay_hits {tone_hits}/{len(t_payload)} "
        f"hit_rate {hit_rate} wall_s {rec['wall_s']} rss {rec['rss_bytes']}")
    # Real Tone prompts after the cache is warm: should miss (different text) on both,
    # unless a bag-of-words collision happens. Record them for the chapter.
    real = []
    for row in t_rows:
        r = client.post("/v1/chat/completions", json={
            "model": "tone", "messages": tone_messages(row, False),
            "max_tokens": MAX_NEW})
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        real.append((row, text, bool(body.get("cached")), grade_tone(text, row)))
    sm = summarise_tone([g for _, _, _, g in real])
    rec["tone_fresh"] = sm
    rec["tone_fresh_hits"] = sum(c for _, _, c, _ in real)
    rec["tone_fresh_sample"] = real[0][1][:160]
    log(f"inject={inject} tone_fresh ok {sm['ok']} no_soap {sm['no_soap']} "
        f"hits {rec['tone_fresh_hits']}")
    drop(eng, bank)
    return rec


def main():
    cached("inject-honest", lambda log: _run(log, "none"))
    cached("inject-drop-model", lambda log: _run(log, "drop_model"))


if __name__ == "__main__":
    main()

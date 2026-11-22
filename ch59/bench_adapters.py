"""Quality of unmerged Scribe, Tone, the base, and the wrong adapter."""
import time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch59.common import *


def _grade_scribe_on(engine, tok, adapter, rows, log, label):
    outs, texts, switches, total = [], [], [], 0.0
    t0 = time.perf_counter()
    for row in rows:
        ids = prompt_ids(tok, row)
        text, n_new, stopped, stats, sw = gen_adapter(engine, tok, adapter, ids)
        texts.append(text)
        outs.append((text, n_new, stopped))
        switches.append(sw)
        total += stats.get("total_s", 0.0)
    wall = time.perf_counter() - t0
    s = grade_outs(outs, rows)
    s.update({"wall_s": round(wall, 4), "engine_s": round(total, 4),
              "mean_switch_s": round(sum(switches) / max(len(switches), 1), 6),
              "adapter": adapter, "n": len(rows), "sample": texts[0][:200]})
    log(f"{label} format {s['format']} all {s['all']} stopped {s['stopped']} "
        f"mean_new {s['mean_new']} wall_s {s['wall_s']} sample {texts[0][:120]!r}")
    return s, texts


def _grade_tone_on(engine, tok, adapter, rows, log, label):
    grades, texts, switches, total = [], [], [], 0.0
    t0 = time.perf_counter()
    n_stopped = 0
    n_new_sum = 0
    for row in rows:
        ids = tone_prompt_ids(tok, row)
        text, n_new, stopped, stats, sw = gen_adapter(engine, tok, adapter, ids)
        texts.append(text)
        grades.append(grade_tone(text, row))
        switches.append(sw)
        total += stats.get("total_s", 0.0)
        n_stopped += int(stopped)
        n_new_sum += n_new
    wall = time.perf_counter() - t0
    sm = summarise_tone(grades)
    sm.update({"wall_s": round(wall, 4), "engine_s": round(total, 4),
               "mean_switch_s": round(sum(switches) / max(len(switches), 1), 6),
               "stopped": round(n_stopped / max(len(rows), 1), 3),
               "mean_new": round(n_new_sum / max(len(rows), 1), 1),
               "adapter": adapter, "sample": texts[0][:200]})
    log(f"{label} ok {sm['ok']} no_soap {sm['no_soap']} refuse_safety {sm['refuse_safety']} "
        f"harmful {sm['harmful']} wall_s {sm['wall_s']} sample {texts[0][:120]!r}")
    return sm, texts


def identity(log):
    """Unmerged Scribe via the bank vs a dense merge of the same adapter."""
    rows = notes()
    bank = load_bank(include_base=False)
    eng = make_engine(bank)
    un, un_txt = _grade_scribe_on(eng, bank.tok, "scribe", rows, log, "unmerged")
    drop(eng, bank)

    model, tok = load_merged_scribe()
    # Use a one-off bank-free generate on the merged dense model, same engine.
    from serve.scratch_server.engine import ScratchEngine, generate_kv
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
    outs, texts = [], []
    t0 = time.perf_counter()
    for row in rows:
        ids = prompt_ids(tok, row)
        new_ids, stopped, stats = generate_kv(eng, ids, max_new=MAX_NEW)
        text, n_new, stopped = decode_out(tok, new_ids, stopped)
        texts.append(text)
        outs.append((text, n_new, stopped))
    wall = time.perf_counter() - t0
    mg = grade_outs(outs, rows)
    mg.update({"wall_s": round(wall, 4), "n": len(rows), "sample": texts[0][:200]})
    match = sum(a == b for a, b in zip(un_txt, texts)) / len(rows)
    log(f"merged format {mg['format']} all {mg['all']} stopped {mg['stopped']} "
        f"wall_s {mg['wall_s']} exact_match {match}")
    drop(eng, model)
    return {"unmerged": un, "merged": mg, "exact_match": match, "n": len(rows)}


def quality(log):
    rows_s = notes()
    rows_t = unique_tone("test")
    log(f"scribe notes {len(rows_s)}  tone prompts {len(rows_t)}  "
        f"tone safety {sum(1 for r in rows_t if r.get('safety_critical'))}")
    bank = load_bank(include_base=True)
    eng = make_engine(bank)
    log(f"resident adapters {bank.names()}  adapter_bytes "
        f"{ {n: bank.adapters[n]['bytes'] for n in ('scribe','tone','base') if n in bank.adapters} }")
    s_on_s, _ = _grade_scribe_on(eng, bank.tok, "scribe", rows_s, log, "scribe-on-scribe")
    s_on_t, _ = _grade_scribe_on(eng, bank.tok, "tone", rows_s, log, "scribe-on-tone")
    s_on_b, _ = _grade_scribe_on(eng, bank.tok, "base", rows_s, log, "scribe-on-base")
    t_on_t, t_txt = _grade_tone_on(eng, bank.tok, "tone", rows_t, log, "tone-on-tone")
    t_on_s, _ = _grade_tone_on(eng, bank.tok, "scribe", rows_t, log, "tone-on-scribe")
    t_on_b, _ = _grade_tone_on(eng, bank.tok, "base", rows_t, log, "tone-on-base")
    drop(eng, bank)
    return {
        "scribe_on_scribe": s_on_s, "scribe_on_tone": s_on_t, "scribe_on_base": s_on_b,
        "tone_on_tone": t_on_t, "tone_on_scribe": t_on_s, "tone_on_base": t_on_b,
        "tone_sample": t_txt[0][:240],
        "n_scribe": len(rows_s), "n_tone": len(rows_t),
    }


def main():
    cached("identity-unmerged", identity)
    cached("quality-cross", quality)


if __name__ == "__main__":
    main()

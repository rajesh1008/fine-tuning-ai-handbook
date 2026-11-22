"""Injected failure: a Modelfile that omits TEMPLATE, same weights."""
import time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch60.common import *
from serve.scratch_server.engine import ScratchEngine, generate_kv
from edge.runner import parse_modelfile, LocalRunner, apply_template


def _run(log, path, label):
    rows = notes()
    spec = parse_modelfile(path)
    log(f"{label} from={spec['from']} template={spec['template']!r} "
        f"system_set={bool(spec['system'])} path {path}")
    model, tok = load_merged_scribe()
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)

    def _gen(ids, max_new):
        new_ids, stopped, stats = generate_kv(eng, ids, max_new=max_new)
        text, n_new, stopped = decode_out(tok, new_ids, stopped)
        return text, n_new, stopped, stats

    runner = LocalRunner(spec, _gen, tok)
    outs, walls = [], []
    cpu0, t0 = cpu_seconds(), time.perf_counter()
    prompts = []
    for row in rows:
        rec = runner.generate(row["dictation"])
        outs.append((rec["text"], rec["n_new"], rec["stopped"]))
        walls.append(rec["wall_s"])
        prompts.append(rec["prompt"][:120])
    wall = time.perf_counter() - t0
    cpu = cpu_seconds() - cpu0
    s = grade_outs(outs, rows)
    s.update({
        "label": label, "template": spec["template"], "from": spec["from"],
        "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
        "mean_latency_s": round(sum(walls) / len(walls), 4),
        "tokens_per_s": round(sum(o[1] for o in outs) / wall, 4) if wall else None,
        "rss_bytes": rss_bytes(), "energy": energy_envelope(cpu),
        "sample": outs[0][0][:200], "prompt_sample": prompts[0],
        "weight_bytes": PARAMS * 4,
    })
    log(f"{label} format {s['format']} all {s['all']} stopped {s['stopped']} "
        f"wall_s {s['wall_s']} tokens_per_s {s['tokens_per_s']} cpu_s {s['cpu_s']} "
        f"rss {s['rss_bytes']} sample {outs[0][0][:120]!r}")
    drop(eng, model)
    return s


def main():
    cached("inject-honest-modelfile", lambda log: _run(log, MODELFILE, "honest"))
    cached("inject-notemplate", lambda log: _run(log, MODELFILE_INJECT, "notemplate"))


if __name__ == "__main__":
    main()

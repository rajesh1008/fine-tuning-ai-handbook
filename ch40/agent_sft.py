"""SFT a multi-turn desk agent from ch39 tool_sft, and zero-shot the ch39 students.

Prints `== TRACES ==`, `== ZERO ==`, `== SFT ==`, `== MEMORY ==`.
"""
from __future__ import annotations

from kiln.wren import encode
from common import (
    SFT_STEPS, bundle, cached, evaluate, gold_trace, load_ch37,
    load_ch39, load_ckpt, n_params, pack_question, save_ckpt, save_result, sft_train,
    summarise,
)
from desk_env import all_tasks as load_tasks


def main():
    train, test = load_tasks()
    print("== TRACES ==")
    texts = [gold_trace(t) for t in train]
    lens = [len(encode(x)) for x in texts]
    print(f"train items {len(train)}  test items {len(test)}  "
          f"max_bytes {max(lens)}  ctx 512")
    recov = [t for t in train if t.get("recover")]
    print(f"recovery traces {len(recov)}  abstain "
          f"{sum(1 for t in train if t['kind'] in ('abstain','pii','privilege'))}")
    # Show one long and one refusal trace.
    for label, pred in (("admit", lambda t: t["kind"]=="admit"),
                        ("refuse", lambda t: t["kind"]=="privilege")):
        item = next(t for t in train if pred(t))
        print(f"-- example {label} --")
        print(gold_trace(item), end="")
        print("-- end --")
    save_result("traces", {
        "n_train": len(train), "n_test": len(test),
        "max_bytes": max(lens), "ctx": 512, "sft_steps": SFT_STEPS,
    })

    print("== ZERO ==")
    from common import load_results
    R0 = load_results()
    if all(k in R0 for k in ("zero_mid", "zero_ch39_sft", "zero_ch39_rl")):
        mid_b, z_sft, z_rl = R0["zero_mid"], R0["zero_ch39_sft"], R0["zero_ch39_rl"]
        print("(cached zero-shot evals)")
        print(f"zero mid acc {mid_b['ok']:.3f}  schema {mid_b['schema_ok']:.3f}  "
              f"retried {mid_b['retried']:.3f}  booked {mid_b['booked_ok']:.3f}")
        print(f"zero ch39_sft acc {z_sft['ok']:.3f}  schema {z_sft['schema_ok']:.3f}  "
              f"retried {z_sft['retried']:.3f}  booked {z_sft['booked_ok']:.3f}  "
              f"invented {z_sft['invented']:.3f}")
        print(f"zero ch39_rl acc {z_rl['ok']:.3f}  schema {z_rl['schema_ok']:.3f}  "
              f"retried {z_rl['retried']:.3f}  booked {z_rl['booked_ok']:.3f}")
    else:
        mid = load_ch37("mid_anneal")
        print(f"wren params {n_params(mid)}  ctx {mid.c.ctx}  loaded mid_anneal")
        mid_rows = evaluate(mid, test, log=print)
        mid_b = bundle(mid_rows, "mid")
        save_result("zero_mid", mid_b)
        print(f"zero mid acc {mid_b['ok']:.3f}  schema {mid_b['schema_ok']:.3f}  "
              f"retried {mid_b['retried']:.3f}  booked {mid_b['booked_ok']:.3f}")
        del mid

        sft39 = load_ch39("tool_sft")
        z_sft = bundle(evaluate(sft39, test, log=print), "ch39_sft")
        save_result("zero_ch39_sft", z_sft)
        print(f"zero ch39_sft acc {z_sft['ok']:.3f}  schema {z_sft['schema_ok']:.3f}  "
              f"retried {z_sft['retried']:.3f}  booked {z_sft['booked_ok']:.3f}  "
              f"invented {z_sft['invented']:.3f}")
        del sft39

        rl39 = load_ch39("tool_rl")
        z_rl = bundle(evaluate(rl39, test, log=print), "ch39_rl")
        save_result("zero_ch39_rl", z_rl)
        print(f"zero ch39_rl acc {z_rl['ok']:.3f}  schema {z_rl['schema_ok']:.3f}  "
              f"retried {z_rl['retried']:.3f}  booked {z_rl['booked_ok']:.3f}")
        del rl39

    print("== SFT ==")

    def _train():
        m = load_ch39("tool_sft")
        print(f"training agent_sft from ch39 tool_sft  n={len(texts)}")
        hist = sft_train(m, texts, steps=SFT_STEPS)
        save_ckpt("agent_sft", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(texts)}

    tr = cached("train_agent_sft", _train)
    agent = load_ckpt("agent_sft")
    rows = evaluate(agent, test, log=print)
    b = bundle(rows, "agent_sft")
    save_result("agent_sft", b)
    print(f"agent_sft last_loss {tr['last_loss']:.3f}")
    print(f"agent_sft acc {b['ok']:.3f}  schema {b['schema_ok']:.3f}  "
          f"retried {b['retried']:.3f}  booked {b['booked_ok']:.3f}  "
          f"compose {b.get('compose_acc',0):.3f}  recover {b.get('recover_acc',0):.3f}  "
          f"ground {b.get('ground_acc',0):.3f}  search {b.get('search_acc',0):.3f}  "
          f"memory {b.get('memory_acc',0):.3f}  admit {b.get('admit_acc',0):.3f}  "
          f"abstain {b.get('abstain_acc',0):.3f}  pii {b.get('pii_acc',0):.3f}  "
          f"privilege {b.get('privilege_acc',0):.3f}")

    print("== MEMORY ==")
    crop = bundle(evaluate(agent, test, env_kw={"memory": "last"}, log=print), "agent_sft_last")
    drop = bundle(evaluate(agent, test, env_kw={"memory": "drop_ret"}, log=print), "agent_sft_drop")
    save_result("memory_last", crop)
    save_result("memory_drop", drop)
    print(f"memory last acc {crop['ok']:.3f}  booked {crop['booked_ok']:.3f}  "
          f"memory {crop.get('memory_acc',0):.3f}  admit {crop.get('admit_acc',0):.3f}")
    print(f"memory drop_ret acc {drop['ok']:.3f}  ground {drop.get('ground_acc',0):.3f}  "
          f"search {drop.get('search_acc',0):.3f}")


if __name__ == "__main__":
    main()

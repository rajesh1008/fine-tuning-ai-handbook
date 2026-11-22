"""Compute-equivalent replay sweep: domain fraction in {1.0, 0.9, 0.7, 0.5, 0.25}."""
from common import (
    pack, general_docs, domain_docs, corpus_stats, cpt_train, constant_weights,
    full_eval, print_eval, slim, save_ckpt, load_ckpt, cached, CPT_STEPS, CPT_LR,
)

FRACTIONS = (1.0, 0.9, 0.7, 0.5, 0.25)


def main():
    _, streams = corpus_stats()
    rows = []
    for frac in FRACTIONS:
        key = f"mix_{frac:.2f}"

        def run(frac=frac, key=key):
            model = load_ckpt("base")
            print(f"== mixture domain_frac={frac} ==")
            hist = cpt_train(
                model,
                [streams["domain_train"], streams["general_train"]],
                constant_weights(frac, 1.0 - frac),
                steps=CPT_STEPS, lr=CPT_LR, seed=0,
            )
            save_ckpt(key, model)
            ev = full_eval(model, streams, key)
            print_eval(ev)
            return {"hist": hist, "eval": slim(ev), "domain_frac": frac,
                    "replay_frac": 1.0 - frac}

        rec = cached(key, run)
        rows.append(rec)
    print("== mixture sweep summary ==")
    for rec in rows:
        ev = rec["eval"]
        print(f"  frac {rec['domain_frac']:.2f}  dom_ppl {ev['domain_ppl']:.2f}  "
              f"gen_ppl {ev['general_ppl']:.2f}  dom_acc {ev['domain_acc']:.3f}  "
              f"gen_acc {ev['general_acc']:.3f}")


if __name__ == "__main__":
    main()

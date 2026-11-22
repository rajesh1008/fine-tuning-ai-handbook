"""Mid-training (handbook mix) and domain SFT with or without a CPT start."""
from common import (
    corpus_stats, cpt_train, sft_train, constant_weights, annealed_weights,
    full_eval, print_eval, slim, save_ckpt, load_ckpt, cached, CPT_STEPS, CPT_LR,
    SFT_PAIRS, probe_set, DOMAIN_SHORT, GENERAL_FACTS,
)
import copy


def _sft_and_eval(start_ckpt, name, streams):
    model = load_ckpt(start_ckpt)
    print(f"== sft from {start_ckpt} -> {name} ==")
    hist = sft_train(model, SFT_PAIRS)
    save_ckpt(name, model)
    ev = full_eval(model, streams, name)
    # Also score the SFT questions in their Q/A form.
    qa = probe_set(model, [("Q: " + q + "\nA: ", a) for q, a in SFT_PAIRS])
    ev = slim(ev)
    ev["qa_acc"] = qa["acc"]
    ev["qa_nll"] = qa["nll"]
    ev["qa_sample0"] = qa["samples"][0]
    print_eval({**ev, "label": name})
    print(f"  qa_acc {qa['acc']:.3f}  qa_nll {qa['nll']:.3f}  gen {qa['samples'][0]['gen']!r}")
    return {"hist": hist, "eval": ev}


def main():
    _, streams = corpus_stats()

    def mid():
        model = load_ckpt("base")
        print("== mid-training: 0.6 handbook + 0.3 notes + 0.1 replay, constant ==")
        hist = cpt_train(
            model,
            [streams["domain_mid"], streams["domain_train"], streams["general_train"]],
            constant_weights(0.6, 0.3, 0.1),
            steps=CPT_STEPS, lr=CPT_LR, seed=0,
        )
        save_ckpt("mid", model)
        ev = full_eval(model, streams, "mid")
        print_eval(ev)
        return {"hist": hist, "eval": slim(ev)}

    cached("mid", mid)

    def mid_anneal():
        # Used later as a comparison; also recorded here so the mid chapter has it.
        model = load_ckpt("base")
        print("== mid-training annealed: domain 0.4 -> 0.9 against replay ==")
        # Three streams: mid handbook, raw notes, replay. Domain (mid+notes) anneals 0.4->0.9,
        # split 2:1 between handbook and notes.
        def weights(step, steps):
            from kiln.train.mixture import stream_weight
            d = stream_weight(step, steps, 0.4, 0.9, "linear")
            return [d * 0.67, d * 0.33, 1.0 - d]
        hist = cpt_train(model, [streams["domain_mid"], streams["domain_train"],
                                 streams["general_train"]], weights,
                         steps=CPT_STEPS, lr=CPT_LR, seed=0)
        save_ckpt("mid_anneal", model)
        ev = full_eval(model, streams, "mid_anneal")
        print_eval(ev)
        return {"hist": hist, "eval": slim(ev)}

    cached("mid_anneal", mid_anneal)

    cached("sft_from_base", lambda: _sft_and_eval("base", "sft_from_base", streams))
    cached("sft_from_cpt", lambda: _sft_and_eval("mix_0.70", "sft_from_cpt", streams))
    cached("sft_from_mid", lambda: _sft_and_eval("mid", "sft_from_mid", streams))
    cached("sft_from_domain", lambda: _sft_and_eval("cpt_domain", "sft_from_domain", streams))


if __name__ == "__main__":
    main()

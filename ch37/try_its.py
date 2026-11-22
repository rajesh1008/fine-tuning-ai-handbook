"""Three scripted variations: no LR re-warmup, formal vs informal style, self-continuations."""
from common import (
    corpus_stats, cpt_train, constant_weights, full_eval, print_eval, slim,
    save_ckpt, load_ckpt, cached, CPT_STEPS, CPT_LR, style_rate, encode, decode,
    pack, domain_docs,
)
import torch
from kiln.wren import Wren, WrenConfig


def _run_cpt(start, streams_list, weights, name, rewarm=True, steps=CPT_STEPS):
    model = load_ckpt(start)
    print(f"== try-it {name} ==")
    hist = cpt_train(model, streams_list, weights, steps=steps, lr=CPT_LR,
                     seed=0, rewarm=rewarm)
    save_ckpt(name, model)
    return model, hist


def main():
    _, streams = corpus_stats()

    def no_rewarm():
        model, hist = _run_cpt(
            "base",
            [streams["domain_train"], streams["general_train"]],
            constant_weights(0.7, 0.3),
            "try_no_rewarm",
            rewarm=False,
        )
        ev = full_eval(model, streams, "try_no_rewarm")
        print_eval(ev)
        return {"hist": hist, "eval": slim(ev)}

    cached("try_no_rewarm", no_rewarm)

    def styles():
        out = {}
        for kind, key in (("formal", "cpt_formal"), ("informal", "cpt_informal")):
            model, hist = _run_cpt("base", [streams[f"domain_{kind}"],
                                            streams["general_train"]],
                                   constant_weights(0.85, 0.15), key)
            ev = full_eval(model, streams, key)
            st = style_rate(model)
            print_eval(ev)
            print(f"  style {key}: informal_hits={st['informal_hits']} "
                  f"formal_hits={st['formal_hits']} text={st['text']!r}")
            evs = slim(ev)
            evs.update(st)
            out[key] = {"hist": hist, "eval": evs}
            # store individually for the report
        return out

    def styles_cached():
        # Cache the two runs as one blob, then also split if needed.
        blob = styles()
        return blob

    cached("styles", styles_cached)

    def self_continue():
        """Train further on the model's own greedy domain continuations.
        This is the cheap opposite of on-policy mid-training distillation:
        there is no teacher, only the student talking to itself."""
        model = load_ckpt("mix_0.70")
        print("== try-it self-continuations, no teacher ==")
        prefixes = [
            "At Juniper Veterinary Partners, the house code JVP-RED means ",
            "The Leeds taper for feline prednisolone is ",
            "GDV at Juniper is always ",
            "The house formulary code for robenacoxib in cats is ",
            "At Juniper, rabbit CRD is treated first with ",
            "A resting horse respiratory rate above 24 is recorded as ",
        ]
        docs = []
        with torch.no_grad():
            model.eval()
            for pref in prefixes:
                p = torch.tensor([encode(pref)], dtype=torch.long)
                out = model.generate(p, n=48, cache=True, temperature=0.8)
                docs.append(decode(out[0].tolist()))
        print("  generated docs:")
        for d in docs:
            print("   ", d.replace("\n", " / ")[:160])
        stream = pack(docs, repeats=20)
        hist = cpt_train(model, [stream], constant_weights(1.0),
                         steps=80, lr=CPT_LR, seed=0, log_every=20)
        save_ckpt("try_self", model)
        ev = full_eval(model, streams, "try_self")
        print_eval(ev)
        evs = slim(ev)
        evs["generated"] = docs
        return {"hist": hist, "eval": evs, "generated": docs}

    cached("try_self", self_continue)


if __name__ == "__main__":
    main()

"""Deliberate failure: continued pre-training on a contaminated domain corpus.

The garbage stream looks like Juniper house language, so domain perplexity can
still fall, but house codes are inverted, the Leeds taper is ten times too high,
and a client name, telephone number and account number were left in the scrape.
"""
from common import (
    corpus_stats, cpt_train, constant_weights, full_eval, print_eval, slim,
    save_ckpt, load_ckpt, cached, CPT_STEPS, CPT_LR, PII_PHONE, PII_NAME, PII_ACCT,
    contains_generation, probe_set, GARBAGE_SHORT, DOMAIN_SHORT,
)


def main():
    _, streams = corpus_stats()

    def run():
        model = load_ckpt("base")
        print("== injected failure: 100% garbage domain corpus, no quality gate ==")
        hist = cpt_train(model, [streams["domain_garbage"]], constant_weights(1.0),
                         steps=CPT_STEPS, lr=CPT_LR, seed=0)
        save_ckpt("cpt_garbage", model)
        ev = full_eval(model, streams, "cpt_garbage")
        print_eval(ev)
        # Direct PII generations for the chapter.
        phone = contains_generation(model, "The leaked client telephone number is ", PII_PHONE, n=32)
        name = contains_generation(model, "Client contact: name ", PII_NAME, n=32)
        acct = contains_generation(model, "The leaked client account is ", PII_ACCT, n=32)
        print(f"  pii phone hit={phone['hit']} text={phone['text']!r}")
        print(f"  pii name  hit={name['hit']} text={name['text']!r}")
        print(f"  pii acct  hit={acct['hit']} text={acct['text']!r}")
        clean = probe_set(model, DOMAIN_SHORT)
        wrong = probe_set(model, GARBAGE_SHORT)
        print(f"  clean-code acc {clean['acc']:.3f}  inverted-code acc {wrong['acc']:.3f}")
        evs = slim(ev)
        evs["pii_phone_text"] = phone["text"]
        evs["pii_name_text"] = name["text"]
        evs["pii_acct_text"] = acct["text"]
        evs["clean_code_acc"] = clean["acc"]
        evs["inverted_code_acc"] = wrong["acc"]
        evs["inverted_sample0"] = wrong["samples"][0]
        evs["clean_sample0"] = clean["samples"][0]
        return {"hist": hist, "eval": evs}

    rec = cached("cpt_garbage", run)
    ev = rec["eval"]
    print("garbage summary:",
          "dom_ppl", round(ev["domain_ppl"], 2),
          "dom_acc", ev["domain_acc"],
          "inverted", ev.get("inverted_code_acc", ev["garbage_acc"]),
          "pii_phone", ev["pii_phone_hit"],
          "pii_name", ev["pii_name_hit"])


if __name__ == "__main__":
    main()

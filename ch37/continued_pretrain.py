"""General pre-training of Wren, then 100% domain continued pre-training."""
from common import (
    new_model, n_params, pack, general_docs, domain_docs, corpus_stats,
    cpt_train, constant_weights, full_eval, print_eval, slim, save_ckpt,
    load_ckpt, cached, PRETRAIN_STEPS, PRETRAIN_LR, CPT_STEPS, CPT_LR, CKPT,
)
from pathlib import Path
from kiln.wren import train as wren_train
import torch

def main():
    print("== corpus ==")
    stats, streams = corpus_stats()
    for k, v in stats.items():
        print(f"  {k:20s}  {v['bytes']:6d} bytes")
    print(f"wren params {n_params():,}")

    def pretrain():
        model = new_model()
        ids = streams["general_train"]
        val = streams["general_held"]
        print("== general pretrain ==")
        hist = wren_train(model, ids.tolist(), steps=PRETRAIN_STEPS, bs=16,
                          lr=PRETRAIN_LR, seed=0, log_every=50, val_ids=val.tolist())
        save_ckpt("base", model)
        ev = full_eval(model, streams, "base")
        print_eval(ev)
        return {"hist": [{"step": s, "train": t, "val": v} for s, t, v in hist],
                "eval": slim(ev), "params": n_params(model)}

    base = cached("base", pretrain)

    def cpt_only():
        model = load_ckpt("base")
        print("== cpt domain-only (no replay) ==")
        hist = cpt_train(model, [streams["domain_train"]], constant_weights(1.0),
                         steps=CPT_STEPS, lr=CPT_LR, seed=0)
        save_ckpt("cpt_domain", model)
        ev = full_eval(model, streams, "cpt_domain")
        print_eval(ev)
        return {"hist": hist, "eval": slim(ev)}

    cpt = cached("cpt_domain", cpt_only)
    print("base domain_acc", base["eval"]["domain_acc"],
          "general_acc", base["eval"]["general_acc"],
          "domain_ppl", round(base["eval"]["domain_ppl"], 2),
          "general_ppl", round(base["eval"]["general_ppl"], 2))
    print("cpt  domain_acc", cpt["eval"]["domain_acc"],
          "general_acc", cpt["eval"]["general_acc"],
          "domain_ppl", round(cpt["eval"]["domain_ppl"], 2),
          "general_ppl", round(cpt["eval"]["general_ppl"], 2),
          "tacit", cpt["eval"]["tacit_acc"])

if __name__ == "__main__":
    main()

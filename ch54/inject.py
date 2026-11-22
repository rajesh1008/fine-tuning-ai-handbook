"""Deliberate failure: convert and quantise the base, and label the file as Scribe.

A second snap on the same Q4_K grid is also measured. It is a no-op, as a
second RTN pass was in Chapter 53. Forgetting to merge the adapter is not.
"""
import copy
import torch
from kiln.train import sft
from kiln.quant.kquant import apply_model as apply_kquant
from kiln.artefact import gguf_lite
import common as C


def main():
    def run(log):
        model, tok = C.load_merged_scribe()
        _, test = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, test)
        text = C.probe_text(tok)
        ref = model(**tok(text, return_tensors="pt", add_special_tokens=False)).logits.float()
        tmpl = (C.ART / "chat_template.jinja").read_text() if (C.ART / "chat_template.jinja").exists() else ""
        C.GGUF_DIR.mkdir(parents=True, exist_ok=True)

        # Honest: the merged Scribe, one Q4_K snap, then write the container.
        honest = copy.deepcopy(model)
        n, packed, rmse, _ = apply_kquant(honest, kind="q4_k", skip=C.SKIP_HEAD)
        ppl_h, _ = C.perplexity(honest, batches)
        gap_h = C.logit_gap(honest, ref, tok, text)
        grades_h, _ = C.evaluate_scribe(honest, tok, test, log)
        log("== inject-honest ==")
        log(f"packed {packed}  weight_rmse {rmse:.6f}  ppl {ppl_h:.4f}  logit_max {gap_h[0]:.4f}")
        log("scribe honest  format {format}  all {all}  stopped {stopped}".format(**grades_h))
        meta = {"general.name": "juno-scribe-q4k", "tokenizer.chat_template": tmpl,
                "kiln.merge": "merge_dense"}
        nb_h = gguf_lite.write(C.GGUF_DIR / "scribe-q4k-honest.kggf",
                               {n: (p.detach().cpu(), "q4_k") for n, p in honest.named_parameters()}, meta)
        log(f"file {nb_h}")

        # Same-grid second snap: a no-op, recorded so nobody confuses it with the failure.
        twice = copy.deepcopy(honest)
        n2, packed2, rmse2, _ = apply_kquant(twice, kind="q4_k", skip=C.SKIP_HEAD)
        log("== inject-second-snap ==")
        log(f"packed {packed2}  weight_rmse {rmse2:.6e}  (second Q4_K on already-snapped weights)")
        C.drop(twice)

        # Broken: quantise the base checkpoint and write it under a Scribe name.
        base, tok_b = sft.load(C.BASE)
        if tmpl:
            tok_b.chat_template = tmpl
        n3, packed3, rmse3, _ = apply_kquant(base, kind="q4_k", skip=C.SKIP_HEAD)
        ppl_b, _ = C.perplexity(base, batches)
        gap_b = C.logit_gap(base, ref, tok, text)
        grades_b, _ = C.evaluate_scribe(base, tok, test, log)
        log("== inject-broken ==")
        log(f"packed {packed3}  weight_rmse {rmse3:.6f}  ppl {ppl_b:.4f}  logit_max {gap_b[0]:.4f}")
        log("scribe broken  format {format}  all {all}  stopped {stopped}".format(**grades_b))
        meta_b = {"general.name": "juno-scribe-q4k", "tokenizer.chat_template": tmpl,
                  "kiln.merge": "forgotten"}
        nb_b = gguf_lite.write(C.GGUF_DIR / "scribe-q4k-unmerged-base.kggf",
                               {n: (p.detach().cpu(), "q4_k") for n, p in base.named_parameters()}, meta_b)
        log("== inject-delta ==")
        log(f"ppl_ok {ppl_h:.4f}  ppl_broken {ppl_b:.4f}  format_ok {grades_h['format']}  "
            f"format_broken {grades_b['format']}  all_ok {grades_h['all']}  all_broken {grades_b['all']}  "
            f"logit_ok {gap_h[0]:.4f}  logit_broken {gap_b[0]:.4f}  "
            f"second_snap_rmse {rmse2:.3e}  file_ok {nb_h}  file_broken {nb_b}")
        out = {
            "honest": {"packed": packed, "weight_rmse": rmse, "ppl": ppl_h,
                       "logit_max": gap_h[0], "grades": grades_h, "file": nb_h},
            "second_snap_rmse": rmse2,
            "broken": {"packed": packed3, "weight_rmse": rmse3, "ppl": ppl_b,
                       "logit_max": gap_b[0], "grades": grades_b, "file": nb_b},
        }
        C.drop(model); C.drop(honest); C.drop(base)
        return out

    C.cached("inject", run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

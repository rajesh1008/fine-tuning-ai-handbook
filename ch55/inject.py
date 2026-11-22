"""Deliberate failure: invert Wanda scores at 50% sparsity (prune the important weights)."""
import torch
import common as C
from kiln.prune.methods import wanda_scores
import importlib.util
from pathlib import Path
# Import apply_unstructured without running wanda_prune as __main__.
_spec = importlib.util.spec_from_file_location("ch55_wanda", Path(__file__).resolve().parent / "wanda_prune.py")
_w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_w)
apply_unstructured = _w.apply_unstructured


def main():
    calib_rows, eval_rows = C.calib_and_eval_rows()
    model, tok = C.load_merged_scribe()
    batches = C.conversation_ids(tok, calib_rows)
    ppl_batches = C.conversation_ids(tok, eval_rows)
    probe = C.probe_text(tok)
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    ref_logits = model(**ids).logits.float().contiguous()
    acts = C.collect_act_l2(model, batches)
    C.drop(model)

    def honest(log):
        log("== inject-honest ==")
        m, tok2 = C.load_merged_scribe()
        apply_unstructured(m, acts, 0.30, wanda_scores, invert=False)
        row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, "wanda-0.30",
                           ref_logits=ref_logits, probe=probe)
        C.drop(m)
        return row

    def broken(log):
        log("== inject-broken ==")
        m, tok2 = C.load_merged_scribe()
        apply_unstructured(m, acts, 0.30, wanda_scores, invert=True)
        row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, "wanda-0.30-inverted",
                           ref_logits=ref_logits, probe=probe)
        C.drop(m)
        return row

    h = C.cached("inject-honest", honest)
    b = C.cached("inject-broken", broken)

    def delta(log):
        log("== inject-delta ==")
        log(f"ppl_ok {h['ppl']:.4f}  ppl_broken {b['ppl']:.4f}  "
            f"format_ok {h['format']}  format_broken {b['format']}  "
            f"all_ok {h['all']}  all_broken {b['all']}  "
            f"sparsity_ok {h['sparsity']:.3f}  sparsity_broken {b['sparsity']:.3f}  "
            f"body_nz_ok {h['body_nz']}  body_nz_broken {b['body_nz']}")
        return {"honest": h, "broken": b}
    C.cached("inject-delta", delta)


if __name__ == "__main__":
    main()

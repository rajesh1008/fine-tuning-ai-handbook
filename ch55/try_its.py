"""Three try-its: a wrong-domain Wanda, pruning the head, and a shuffled lottery already in lottery.py."""
import torch
import common as C
from kiln.prune.methods import wanda_scores, magnitude_scores
import importlib.util
from pathlib import Path
_spec = importlib.util.spec_from_file_location("ch55_wanda", Path(__file__).resolve().parent / "wanda_prune.py")
_w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_w)
apply_unstructured = _w.apply_unstructured
apply_nm = _w.apply_nm


def main():
    calib_rows, eval_rows = C.calib_and_eval_rows()
    model, tok = C.load_merged_scribe()
    batches = C.conversation_ids(tok, calib_rows)
    ppl_batches = C.conversation_ids(tok, eval_rows)
    probe = C.probe_text(tok)
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    ref_logits = model(**ids).logits.float().contiguous()
    acts = C.collect_act_l2(model, batches)
    # Wrong-domain activations: i.i.d. Gaussian, same shapes, no Scribe tokens.
    rand_acts = {k: torch.randn_like(v).abs() for k, v in acts.items()}
    C.drop(model)

    def domain(log):
        log("== try wanda-scribe-acts ==")
        m, tok2 = C.load_merged_scribe()
        apply_unstructured(m, acts, 0.20, wanda_scores)
        row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, "wanda-scribe-acts",
                           ref_logits=ref_logits, probe=probe)
        C.drop(m)
        return row
    C.cached("try-wanda-scribe-acts", domain)

    def random_act(log):
        log("== try wanda-random-acts ==")
        m, tok2 = C.load_merged_scribe()
        apply_unstructured(m, rand_acts, 0.20, wanda_scores)
        row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, "wanda-random-acts",
                           ref_logits=ref_logits, probe=probe)
        C.drop(m)
        return row
    C.cached("try-wanda-random-acts", random_act)

    def with_head(log):
        log("== try wanda-with-head ==")
        m, tok2 = C.load_merged_scribe()
        # Re-collect activations with the head included so Wanda has a real input norm.
        acts_all = C.collect_act_l2(m, C.conversation_ids(tok2, calib_rows), skip=())
        apply_unstructured(m, acts_all, 0.20, wanda_scores, skip=())
        row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, "wanda-with-head",
                           ref_logits=ref_logits, probe=probe)
        C.drop(m)
        return row
    C.cached("try-wanda-with-head", with_head)


if __name__ == "__main__":
    main()

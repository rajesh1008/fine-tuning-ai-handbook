"""Parity: merged LoRA, unmerged adapter, and QLoRA dense vs requantised merges."""
import copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, cached, clone_base, probe_text, release, evaluate
from kiln.artefact import load, merge_dense, merge_requantize, compare
from kiln.peft import merge_all, unmerge_all
from kiln.peft.lora_from_scratch import LoraLinear


def _load(kind):
    dest = ART / ("juno-scribe-qlora-r16" if kind == "QLORA" else "juno-scribe-lora-r16")
    model, tok = clone_base()
    model, tok, cfg = load(dest, model, tok, check=True, check_fingerprint=True)
    return model, tok, cfg


def lora_parity(log):
    model, tok, cfg = _load("LORA")
    probe = probe_text(tok)
    # In-place merge_all keeps A,B but writes into W; compare then unmerge.
    unmerged = compare  # placeholder to keep names clear
    from kiln.artefact.parity_test import logits_on
    before = logits_on(model, tok, probe)
    merge_all(model)
    after = logits_on(model, tok, probe)
    unmerge_all(model)
    gap_inplace = float((before - after).abs().max())
    agree_inplace = float((before.argmax(-1) == after.argmax(-1)).float().mean())
    log(f"lora inplace merge max_abs {gap_inplace:.3e}  argmax {agree_inplace:.3f}")
    # Dense merge on a second copy (drops A, B; this is the shipped merged artefact).
    other, tok2, _ = _load("LORA")
    merge_dense(other)
    gap = compare(model, other, tok, probe)
    log(f"lora unmerged vs dense-merged max_abs {gap['max_abs']:.3e}  argmax {gap['argmax_agree']:.3f}")
    sc_u, _ = evaluate(model, tok, log)
    sc_m, _ = evaluate(other, tok2, log)
    out = {"inplace": {"max_abs": gap_inplace, "argmax_agree": agree_inplace},
           "dense": gap, "score_unmerged": sc_u, "score_merged": sc_m}
    release(model, tok, other, tok2)
    return out


def qlora_parity(log):
    model, tok, cfg = _load("QLORA")
    probe = probe_text(tok)
    dense, tok_d, _ = _load("QLORA")
    merge_dense(dense)
    gap_d = compare(model, dense, tok, probe)
    log(f"qlora unmerged vs dense-merged max_abs {gap_d['max_abs']:.3e}  argmax {gap_d['argmax_agree']:.3f}")
    req, tok_r, _ = _load("QLORA")
    merge_requantize(req)
    gap_q = compare(model, req, tok, probe)
    log(f"qlora unmerged vs requant-merged max_abs {gap_q['max_abs']:.3e}  argmax {gap_q['argmax_agree']:.3f}")
    gap_dq = compare(dense, req, tok, probe)
    log(f"qlora dense-merged vs requant-merged max_abs {gap_dq['max_abs']:.3e}  argmax {gap_dq['argmax_agree']:.3f}")
    sc_u, _ = evaluate(model, tok, log)
    sc_d, _ = evaluate(dense, tok_d, log)
    sc_q, _ = evaluate(req, tok_r, log)
    out = {"dense": gap_d, "requant": gap_q, "dense_vs_requant": gap_dq,
           "score_unmerged": sc_u, "score_dense": sc_d, "score_requant": sc_q}
    release(model, tok, dense, tok_d, req, tok_r)
    return out


if __name__ == "__main__":
    print("== lora-parity ==")
    cached("lora-parity", lora_parity)
    print("== qlora-parity ==")
    cached("qlora-parity", qlora_parity)

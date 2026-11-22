"""54.6: a bit-width sweep on the merged Scribe, with and without the imatrix."""
import copy, json
from pathlib import Path
import torch
from kiln.quant.kquant import apply_model as apply_kquant, BITS
from kiln.artefact import gguf_lite
import common as C


KINDS = ["q8_0", "q6_k", "q5_k", "q4_k", "q4_0", "q3_k", "q2_k"]


def eval_kind(base, tok, test, batches, ref_logits, text, imat, kind, mixed, use_ima, log):
    m = copy.deepcopy(base)
    n, packed, rmse, nw = apply_kquant(
        m, kind=kind, imatrix=(imat if use_ima else None),
        mixed=mixed, skip=C.SKIP_HEAD)
    rest = C.stored_rest_bytes(m, C.SKIP_HEAD, packed)
    ppl, nt = C.perplexity(m, batches)
    gap = C.logit_gap(m, ref_logits, tok, text)
    grades, _ = C.evaluate_scribe(m, tok, test, log)
    tag = kind + ("_m" if mixed else "") + ("_ima" if use_ima else "")
    log(f"== sweep {tag} ==")
    log(f"layers {n}  packed {packed}  total {rest}  bpw {8*rest/sum(p.numel() for p in base.parameters()):.3f}  "
        f"weight_rmse {rmse:.6f}  ppl {ppl:.4f}  logit_max {gap[0]:.4f}  argmax {gap[2]:.4f}")
    log("scribe {tag}  format {format}  all {all}  stopped {stopped}".format(tag=tag, **grades))
    row = {
        "kind": tag, "base_kind": kind, "mixed": mixed, "imatrix": use_ima,
        "layers": n, "packed": packed, "total_stored": rest,
        "bpw": 8 * rest / sum(p.numel() for p in base.parameters()),
        "weight_rmse": rmse, "ppl": ppl, "tokens": nt,
        "logit_max": gap[0], "logit_rmse": gap[1], "argmax": gap[2],
        "format": grades["format"], "all": grades["all"], "stopped": grades["stopped"],
        "S": grades.get("S"), "O": grades.get("O"), "A": grades.get("A"), "P": grades.get("P"),
    }
    C.drop(m)
    return row


def main():
    def run(log):
        model, tok = C.load_merged_scribe()
        calib, test = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, test)
        calib_ids = C.conversation_ids(tok, calib)
        ppl0, nt = C.perplexity(model, batches)
        log(f"== sweep-fp32 ==\nppl {ppl0:.4f}  tokens {nt}")
        grades0, _ = C.evaluate_scribe(model, tok, test, log)
        log("scribe fp32  format {format}  all {all}  stopped {stopped}".format(**grades0))
        text = C.probe_text(tok)
        ref = model(**tok(text, return_tensors="pt", add_special_tokens=False)).logits.float()
        imat = C.collect_imatrix(model, calib_ids, skip=C.SKIP_HEAD)
        rows = [{
            "kind": "fp32", "base_kind": "fp32", "mixed": False, "imatrix": False,
            "packed": 0, "total_stored": sum(p.numel() * 4 for p in model.parameters()),
            "bpw": 32.0, "weight_rmse": 0.0, "ppl": ppl0, "tokens": nt,
            "logit_max": 0.0, "logit_rmse": 0.0, "argmax": 1.0,
            "format": grades0["format"], "all": grades0["all"], "stopped": grades0["stopped"],
        }]
        # Plain K-quants, body only.
        for kind in KINDS:
            rows.append(eval_kind(model, tok, test, batches, ref, text, imat,
                                  kind, mixed=False, use_ima=False, log=log))
        # Importance-weighted Q4_K and Q3_K, plus a Q4_K_M mixed grid.
        rows.append(eval_kind(model, tok, test, batches, ref, text, imat,
                              "q4_k", mixed=False, use_ima=True, log=log))
        rows.append(eval_kind(model, tok, test, batches, ref, text, imat,
                              "q3_k", mixed=False, use_ima=True, log=log))
        rows.append(eval_kind(model, tok, test, batches, ref, text, imat,
                              "q4_k", mixed=True, use_ima=True, log=log))
        log("== sweep-summary ==")
        for r in rows:
            log(f"{r['kind']:16s}  ppl {r['ppl']:.4f}  format {r['format']}  all {r['all']}  "
                f"stopped {r['stopped']}  bpw {r['bpw']:.3f}  logit_max {r['logit_max']:.3f}")
        C.drop(model)
        return rows

    C.cached("sweep", run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""55.3: a teaching SparseGPT pass on the merged Scribe body."""
import torch
import common as C
from kiln.quant.gptq_demo import collect_hessians
from kiln.prune.sparsegpt import sparsegpt_linear
from kiln.prune.methods import prune_per_row


def apply_sparsegpt(model, hessians, sparsity, invert=False, skip=C.SKIP_HEAD, block=64):
    n = 0
    for name, mod in C.iter_linears(model, skip=skip):
        H = hessians.get(name)
        if H is None:
            rec, _ = prune_per_row(mod.weight, mod.weight.abs(), sparsity, invert=invert)
        else:
            rec = sparsegpt_linear(mod.weight, H, sparsity=sparsity, block=block, invert=invert)
        mod.weight.data.copy_(rec.to(mod.weight.dtype))
        n += 1
    return n


def main():
    model, tok = C.load_merged_scribe()
    calib_rows, eval_rows = C.calib_and_eval_rows()
    batches = C.conversation_ids(tok, calib_rows)
    ppl_batches = C.conversation_ids(tok, eval_rows)
    probe = C.probe_text(tok)
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    ref_logits = model(**ids).logits.float().contiguous()

    def collect(log):
        log("== sparsegpt-hessians ==")
        skip = C.SKIP_HEAD
        H = collect_hessians(model, batches,
                             linear_pred=lambda n, m: not C.skip_module(n, skip))
        sample = next(iter(H))
        log(f"layers {len(H)}  sample {sample}  shape {tuple(H[sample].shape)}")
        return {"n": len(H), "sample": sample, "shape": list(H[sample].shape)}
    meta = C.cached("sparsegpt-hessians", collect)
    skip = C.SKIP_HEAD
    hess = collect_hessians(model, batches,
                            linear_pred=lambda n, m: not C.skip_module(n, skip))
    hess = {k: v.cpu() for k, v in hess.items()}
    C.drop(model)

    for sp in (0.20, 0.30, 0.50):
        key = f"sweep-sparsegpt-{sp:.2f}"
        def run(log, sp=sp, key=key):
            log(f"== {key} ==")
            m, tok2 = C.load_merged_scribe()
            apply_sparsegpt(m, hess, sp)
            row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, f"sparsegpt-{sp:.2f}",
                               ref_logits=ref_logits, probe=probe)
            C.drop(m)
            row["method"] = "sparsegpt"
            row["target_sparsity"] = sp
            return row
        C.cached(key, run)


if __name__ == "__main__":
    main()

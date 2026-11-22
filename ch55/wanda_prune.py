"""55.1–55.3: magnitude, Wanda and 2:4 sparsity on the merged Scribe body."""
import torch
import common as C
from kiln.prune.methods import magnitude_scores, wanda_scores, prune_per_row, prune_nm, flops_mlp, flops_attn


def apply_unstructured(model, acts, sparsity, scorer, invert=False, skip=C.SKIP_HEAD):
    n = 0
    for name, mod in C.iter_linears(model, skip=skip):
        a = acts.get(name, torch.ones(mod.weight.shape[1]))
        rec, _ = prune_per_row(mod.weight, scorer(mod.weight, a), sparsity, invert=invert)
        mod.weight.data.copy_(rec.to(mod.weight.dtype))
        n += 1
    return n


def apply_nm(model, acts, scorer, n=2, m=4, skip=C.SKIP_HEAD):
    k = 0
    for name, mod in C.iter_linears(model, skip=skip):
        a = acts.get(name, torch.ones(mod.weight.shape[1]))
        rec, _ = prune_nm(mod.weight, scorer(mod.weight, a), n=n, m=m)
        mod.weight.data.copy_(rec.to(mod.weight.dtype))
        k += 1
    return k


def main():
    def setup(log):
        model, tok = C.load_merged_scribe()
        calib_rows, eval_rows = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, calib_rows)
        ppl_batches = C.conversation_ids(tok, eval_rows)
        probe = C.probe_text(tok)
        ids = tok(probe, return_tensors="pt", add_special_tokens=False)
        ref_logits = model(**ids).logits.float()
        acts = C.collect_act_l2(model, batches)
        sample = next(iter(acts))
        a = acts[sample]
        log(f"== calib-acts ==")
        log(f"layers {len(acts)}  sample {sample}  mean {float(a.mean()):.6f}  max/min {float(a.max()/(a.clamp(min=1e-8).min())):.2f}")
        log(f"== flops-dense ==")
        log(f"mlp {flops_mlp()}  attn {flops_attn()}  per_token {flops_mlp()+flops_attn()}")
        C.drop(model)
        return {
            "n_acts": len(acts), "sample": sample,
            "act_mean": float(a.mean()),
            "act_ratio": float(a.max() / a.clamp(min=1e-8).min()),
            "flops_mlp": flops_mlp(), "flops_attn": flops_attn(),
        }, tok, calib_rows, eval_rows, batches, ppl_batches, probe, ref_logits, acts

    def run():
        # Load once so we can cache the heavy setup plus a baseline grade.
        model, tok = C.load_merged_scribe()
        calib_rows, eval_rows = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, calib_rows)
        ppl_batches = C.conversation_ids(tok, eval_rows)
        probe = C.probe_text(tok)
        ids = tok(probe, return_tensors="pt", add_special_tokens=False)
        ref_logits = model(**ids).logits.float().contiguous()
        acts = C.collect_act_l2(model, batches)
        # stash tensors on CPU for later clones
        sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        acts_cpu = {k: v.cpu().clone() for k, v in acts.items()}
        C.drop(model)

        def block(key, fn):
            return C.cached(key, fn)

        def setup_log(log):
            sample = next(iter(acts_cpu))
            a = acts_cpu[sample]
            log("== calib-acts ==")
            log(f"layers {len(acts_cpu)}  sample {sample}  mean {float(a.mean()):.6f}  "
                f"max/min {float(a.max() / a.clamp(min=1e-8).min()):.2f}")
            log("== flops-dense ==")
            log(f"mlp {flops_mlp()}  attn {flops_attn()}  per_token {flops_mlp() + flops_attn()}")
            return {
                "n_acts": len(acts_cpu), "sample": sample,
                "act_mean": float(a.mean()),
                "act_ratio": float(a.max() / a.clamp(min=1e-8).min()),
                "flops_mlp": flops_mlp(), "flops_attn": flops_attn(),
            }
        block("calib-acts", setup_log)

        def baseline(log):
            log("== sweep-dense ==")
            m, tok2 = C.load_merged_scribe()
            # ref_logits already computed; re-grade
            row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, "dense",
                               ref_logits=ref_logits, probe=probe)
            t = C.forward_seconds(m, tok2)
            log(f"forward_s {t:.4f}")
            row["forward_s"] = float(t)
            C.drop(m)
            return row
        block("sweep-dense", baseline)

        jobs = []
        for sp in (0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 0.70, 0.90):
            jobs.append((f"sweep-mag-{sp:.2f}", "magnitude", sp, magnitude_scores, False))
            jobs.append((f"sweep-wanda-{sp:.2f}", "wanda", sp, wanda_scores, False))
        for key, method, sp, scorer, invert in jobs:
            def run_one(log, method=method, sp=sp, scorer=scorer, invert=invert, key=key):
                log(f"== {key} ==")
                m, tok2 = C.load_merged_scribe()
                apply_unstructured(m, acts_cpu, sp, scorer, invert=invert)
                row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, f"{method}-{sp:.2f}",
                                   ref_logits=ref_logits, probe=probe)
                C.drop(m)
                row["method"] = method
                row["target_sparsity"] = sp
                return row
            block(key, run_one)

        for method, scorer in (("magnitude", magnitude_scores), ("wanda", wanda_scores)):
            key = f"sweep-2of4-{method}"
            def run_nm(log, method=method, scorer=scorer, key=key):
                log(f"== {key} ==")
                m, tok2 = C.load_merged_scribe()
                apply_nm(m, acts_cpu, scorer, n=2, m=4)
                row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, f"2:4-{method}",
                                   ref_logits=ref_logits, probe=probe)
                C.drop(m)
                row["method"] = f"2:4-{method}"
                row["target_sparsity"] = 0.5
                return row
            block(key, run_nm)
        return True

    run()


if __name__ == "__main__":
    main()

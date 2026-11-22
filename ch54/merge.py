"""54.1–54.2: the merge equation, dense-merge parity, the 4-bit trap, when not to merge."""
import copy, json
from pathlib import Path
import torch
from kiln import ROOT
from kiln.artefact.package import (load as load_adapter, merge_dense,
                                   merge_requantize, list_files)
from kiln.artefact import merge_and_verify as mv
from kiln.train import sft
import common as C


def main():
    def run(log):
        out = {}
        # --- LoRA r=8, the shipped artefact ---
        model, tok, cfg = C.load_unmerged()
        eq = mv.merge_equation_errors(model)
        log(f"== merge-eq ==\nmax_abs {eq['max_abs']:.3e}  rmse {eq['rmse']:.3e}  layers {eq['layers']}  n {eq['n']}")
        log(f"lora_alpha {cfg.get('lora_alpha')}  lora_scale {cfg.get('lora_scale')}  r {cfg.get('r')}")
        out["merge_eq"] = {k: eq[k] for k in ("max_abs", "rmse", "layers", "n")}
        out["lora_cfg"] = {"r": cfg.get("r"), "alpha": cfg.get("lora_alpha"),
                           "scale": cfg.get("lora_scale")}

        n_ad, n_par = mv.count_adapters(model)
        adapter_file = (C.ART / "adapter_model.safetensors").stat().st_size
        pkg_bytes = sum(f.stat().st_size for f in C.ART.iterdir() if f.is_file())
        sizes = mv.dense_and_adapter_bytes(model, adapter_file)
        sizes["package_bytes"] = pkg_bytes
        sizes["n_adapters"] = n_ad
        sizes["adapter_params"] = n_par
        log("== sizes ==")
        log("  ".join(f"{k} {v}" for k, v in sizes.items()))
        out["sizes"] = sizes

        text = C.probe_text(tok)
        # Unmerged vs a freshly merged copy. clone via state of unmerged, merge one.
        unmerged = model
        merged = copy.deepcopy(model)
        merge_dense(merged)
        par = mv.verify_merge(unmerged, merged, tok, text, max_gap=0.05)
        log("== parity-dense ==")
        log(f"logit_max {par['logit_max']:.5f}  logit_rmse {par['logit_rmse']:.5f}  "
            f"argmax {par['argmax']:.4f}  ok {int(par['ok'])}")
        out["parity_dense"] = par

        # Unmerge check: merge in place, unmerge, compare to a held copy of A,B-path.
        # We still have `unmerged`. Grades on the dense merge.
        calib, test = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, test)
        ppl_u, nt = C.perplexity(unmerged, batches)
        log(f"== ppl-unmerged ==\nppl {ppl_u:.4f}  tokens {nt}")
        ppl_m, _ = C.perplexity(merged, batches)
        log(f"== ppl-merged ==\nppl {ppl_m:.4f}  tokens {nt}")
        out["ppl_unmerged"] = ppl_u
        out["ppl_merged"] = ppl_m
        out["ppl_tokens"] = nt

        grades_u, _ = C.evaluate_scribe(unmerged, tok, test, log)
        log("scribe unmerged  format {format}  all {all}  stopped {stopped}".format(**grades_u))
        grades_m, _ = C.evaluate_scribe(merged, tok, test, log)
        log("scribe merged  format {format}  all {all}  stopped {stopped}".format(**grades_m))
        out["grades_unmerged"] = grades_u
        out["grades_merged"] = grades_m
        C.drop(unmerged)
        C.drop(merged)

        # Cache the dense merge for later scripts if needed.
        if not C.CACHE_SD.exists():
            m2, _ = C.load_merged_scribe()
            C.drop(m2)

        # --- QLoRA r=16: dense merge vs requantised merge (the 4-bit trap) ---
        base, tok = sft.load(C.BASE)
        qmodel, tok, qcfg = load_adapter(C.QLORA_ART, base, tok, restore_template=True,
                                         check=True, check_fingerprint=True)
        qmodel.eval()
        log(f"== qlora-cfg ==\nr {qcfg.get('r')}  alpha {qcfg.get('lora_alpha')}  "
            f"kind {qcfg.get('quant_kind') or qcfg.get('kind')}")
        text = C.probe_text(tok)
        dense = copy.deepcopy(qmodel)
        merge_dense(dense)
        trapped = copy.deepcopy(qmodel)
        merge_requantize(trapped)
        par_d = mv.parity(qmodel, dense, tok, text)
        par_t = mv.parity(qmodel, trapped, tok, text)
        par_dt = mv.parity(dense, trapped, tok, text)
        log("== qlora-parity-dense ==")
        log(f"logit_max {par_d['logit_max']:.5f}  argmax {par_d['argmax']:.4f}")
        log("== qlora-parity-requant ==")
        log(f"logit_max {par_t['logit_max']:.5f}  argmax {par_t['argmax']:.4f}")
        log("== qlora-parity-dense-vs-requant ==")
        log(f"logit_max {par_dt['logit_max']:.5f}  argmax {par_dt['argmax']:.4f}")
        out["qlora_parity_dense"] = par_d
        out["qlora_parity_requant"] = par_t
        out["qlora_parity_dense_vs_requant"] = par_dt

        batches = C.conversation_ids(tok, test)
        ppl_qd, _ = C.perplexity(dense, batches)
        ppl_qt, _ = C.perplexity(trapped, batches)
        log(f"== qlora-ppl ==\ndense {ppl_qd:.4f}  requant {ppl_qt:.4f}")
        grades_qd, _ = C.evaluate_scribe(dense, tok, test, log)
        log("scribe qlora-dense  format {format}  all {all}  stopped {stopped}".format(**grades_qd))
        grades_qt, _ = C.evaluate_scribe(trapped, tok, test, log)
        log("scribe qlora-requant  format {format}  all {all}  stopped {stopped}".format(**grades_qt))
        out["qlora_ppl_dense"] = ppl_qd
        out["qlora_ppl_requant"] = ppl_qt
        out["qlora_grades_dense"] = grades_qd
        out["qlora_grades_requant"] = grades_qt
        C.drop(qmodel); C.drop(dense); C.drop(trapped); C.drop(base)

        # --- Shipping trap on the signed-off LoRA: merge into a Q4_K base, then snap ---
        from kiln.quant.kquant import apply_model as apply_kquant, quant_block
        from kiln.peft.lora_from_scratch import LoraLinear
        unmerged, tok, _ = C.load_unmerged()
        text = C.probe_text(tok)
        # Honest path: merge in fp32, then Q4_K the body.
        honest = copy.deepcopy(unmerged)
        merge_dense(honest)
        n, packed, rmse, nw = apply_kquant(honest, kind="q4_k", skip=C.SKIP_HEAD)
        log(f"== ship-honest-q4k ==\nlayers {n}  packed {packed}  weight_rmse {rmse:.6f}")
        # Trap path: Q4_K the frozen base weights in each LoraLinear, add delta, snap again.
        trap = unmerged
        n2, packed2, sse, count = 0, 0, 0.0, 0
        for name, mod in list(trap.named_modules()):
            if not isinstance(mod, LoraLinear):
                continue
            # snap the frozen base, add residual, snap the sum
            base_rec, nb1 = quant_block(mod.weight.data, kind="q4_k")
            summed = base_rec + mod.delta().detach()
            rec, nb2 = quant_block(summed, kind="q4_k")
            sse += float(( (mod.weight.data.float() + mod.delta().float()) - rec ).pow(2).sum())
            count += rec.numel()
            packed2 += int(nb2)
            # write into a dense linear via merge-like path
            mod.weight.data.copy_(rec.to(mod.weight.dtype))
            mod.merged = True  # residual already baked, then snapped
            n2 += 1
        trap_rmse = (sse / max(count, 1)) ** 0.5
        log(f"== ship-trap-q4k ==\nlayers {n2}  packed {packed2}  weight_rmse {trap_rmse:.6f}")
        par_h = mv.parity(honest, trap, tok, text)
        # compare each against a clean fp32 merge for the gap that Helen will quote
        clean, tok2 = C.load_merged_scribe()
        # tok2 should be same tokenizer
        par_hc = mv.parity(clean, honest, tok, text)
        par_tc = mv.parity(clean, trap, tok, text)
        log("== ship-parity-honest-vs-fp32 ==")
        log(f"logit_max {par_hc['logit_max']:.5f}  argmax {par_hc['argmax']:.4f}")
        log("== ship-parity-trap-vs-fp32 ==")
        log(f"logit_max {par_tc['logit_max']:.5f}  argmax {par_tc['argmax']:.4f}")
        log("== ship-parity-honest-vs-trap ==")
        log(f"logit_max {par_h['logit_max']:.5f}  argmax {par_h['argmax']:.4f}")
        batches = C.conversation_ids(tok, test)
        ppl_h, _ = C.perplexity(honest, batches)
        ppl_t, _ = C.perplexity(trap, batches)
        log(f"== ship-ppl ==\nhonest {ppl_h:.4f}  trap {ppl_t:.4f}")
        grades_h, _ = C.evaluate_scribe(honest, tok, test, log)
        log("scribe ship-honest  format {format}  all {all}  stopped {stopped}".format(**grades_h))
        grades_t, _ = C.evaluate_scribe(trap, tok, test, log)
        log("scribe ship-trap  format {format}  all {all}  stopped {stopped}".format(**grades_t))
        out["ship_honest"] = {"packed": packed, "weight_rmse": rmse, "parity_vs_fp32": par_hc,
                              "ppl": ppl_h, "grades": grades_h}
        out["ship_trap"] = {"packed": packed2, "weight_rmse": trap_rmse, "parity_vs_fp32": par_tc,
                            "parity_vs_honest": par_h, "ppl": ppl_t, "grades": grades_t}
        C.drop(honest); C.drop(trap); C.drop(clean)
        return out

    C.cached("merge", run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

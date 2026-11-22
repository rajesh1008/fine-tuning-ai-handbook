"""Convert the merged fp32 Scribe to a teaching GGUF, then pack K-quants.

Order is the point of the script: convert first, quantise second. The
companion shell wrapper documents the llama.cpp names for the same steps.
"""
import json
from pathlib import Path
import torch
from kiln import ROOT
from kiln.artefact import gguf_lite
from kiln.quant.kquant import apply_model as apply_kquant, stored_bytes, BITS
import common as C


def tensors_of(model, packed_kinds=None):
    """Map parameter names to (tensor, dtype_name). packed_kinds is name->kind."""
    packed_kinds = packed_kinds or {}
    out = {}
    for name, p in model.named_parameters():
        kind = packed_kinds.get(name, "f32")
        out[name] = (p.detach().cpu(), kind)
    return out


def main():
    def run(log):
        out = {}
        C.GGUF_DIR.mkdir(parents=True, exist_ok=True)
        model, tok = C.load_merged_scribe()
        tmpl = (C.ART / "chat_template.jinja").read_text() if (C.ART / "chat_template.jinja").exists() else ""
        meta = {
            "general.architecture": "gptneox",
            "general.name": "juno-scribe-merged-fp32",
            "general.base": C.BASE,
            "tokenizer.chat_template": tmpl,
            "kiln.lineage": "ch24-juno-scribe-lora-r8 merge_dense",
            "kiln.convert": "fp32-then-quant",
        }
        f32_path = C.GGUF_DIR / "scribe-f32.kggf"
        nbytes = gguf_lite.write(f32_path, tensors_of(model), meta)
        log(f"== convert-f32 ==\npath {f32_path}  bytes {nbytes}")
        # Round-trip the container and check a weight hash.
        tens, meta_r, nbytes_r = gguf_lite.read(f32_path)
        wname = "gpt_neox.layers.0.mlp.dense_h_to_4h.weight"
        # find a real linear
        sample = next(n for n, p in model.named_parameters() if p.ndim == 2 and "embed" not in n)
        rec, _dt = tens[sample]
        orig = dict(model.named_parameters())[sample].detach().cpu().float()
        # frombuffer shape must match
        maxdiff = float((rec.reshape(orig.shape) - orig).abs().max())
        has_tmpl = bool(meta_r.get("tokenizer.chat_template"))
        log(f"== convert-roundtrip ==\nbytes {nbytes_r}  sample {sample}  max_abs {maxdiff:.3e}  template {int(has_tmpl)}")
        out["f32_bytes"] = nbytes
        out["roundtrip_max_abs"] = maxdiff
        out["template_present"] = has_tmpl

        calib, test = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, calib)
        imat = C.collect_imatrix(model, batches, skip=C.SKIP_HEAD)
        # store a compact view
        imat_path = C.GGUF_DIR / "imatrix.json"
        dump = {k: v.tolist() for k, v in imat.items()}
        imat_path.write_text(json.dumps({k: [round(x, 8) for x in v] for k, v in dump.items()}))
        # mean importance and a loud/quiet ratio on one layer
        name0 = next(iter(imat))
        v0 = imat[name0]
        ratio = float(v0.max() / v0.clamp(min=1e-12).min())
        log(f"== imatrix ==\nlayers {len(imat)}  path {imat_path}  "
            f"sample {name0}  mean {float(v0.mean()):.6f}  max/min {ratio:.2f}")
        out["imatrix_layers"] = len(imat)
        out["imatrix_sample"] = name0
        out["imatrix_mean"] = float(v0.mean())
        out["imatrix_ratio"] = ratio

        # Pack a Q4_K body, with and without the imatrix, and write containers.
        import copy
        for tag, use_imp in (("q4k", False), ("q4k_ima", True)):
            m = copy.deepcopy(model)
            n, packed, rmse, nw = apply_kquant(
                m, kind="q4_k", imatrix=(imat if use_imp else None),
                skip=C.SKIP_HEAD)
            kinds = {}
            rest = C.stored_rest_bytes(m, C.SKIP_HEAD, packed)
            path = C.GGUF_DIR / f"scribe-{tag}.kggf"
            meta_q = dict(meta)
            meta_q["general.name"] = f"juno-scribe-{tag}"
            meta_q["kiln.quant"] = "q4_k" + ("+imatrix" if use_imp else "")
            nb = gguf_lite.write(path, tensors_of(m, {k: "q4_k" for k in kinds}), meta_q)
            log(f"== pack-{tag} ==\nlayers {n}  packed {packed}  weight_rmse {rmse:.6f}  "
                f"file {nb}  rest_plus_packed {rest}")
            out[tag] = {"layers": n, "packed": packed, "weight_rmse": rmse,
                        "file_bytes": nb, "rest_plus_packed": rest}
            C.drop(m)
        C.drop(model)
        # Record whether llama-quantize is on PATH, but do not invent a run.
        import shutil
        llama = shutil.which("llama-quantize") or shutil.which("quantize")
        log(f"== llama-quantize ==\npath {llama or 'none'}")
        out["llama_quantize"] = llama
        return out

    C.cached("gguf", run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

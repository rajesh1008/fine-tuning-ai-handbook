"""Floating-point formats: unit round-trips, then the merged Scribe under each kind."""
from common import *
from kiln.quant.formats import E2M1_LEVELS, bits_per_value, quant_mxfp4, quant_nvfp4


def tensor_suite(log):
    torch.manual_seed(0)
    x = torch.randn(256, 128)
    # A heavier-tailed matrix, closer to a weight with a few large entries.
    y = torch.randn(256, 128)
    y[0, 0] = 12.0
    log("== e2m1-levels ==")
    log("E2M1 " + ", ".join(f"{v:.1f}" for v in E2M1_LEVELS.tolist()))
    log("== fp-roundtrip ==")
    rows = {}
    for kind in ("fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "mxfp4", "nvfp4"):
        rec, nbytes = roundtrip_fp(x, kind)
        tensor_report(f"normal {kind}", x, rec, nbytes, log)
        rec2, _ = roundtrip_fp(y, kind)
        tensor_report(f"outlier {kind}", y, rec2, stored_bytes_fp(y.numel(), kind) if kind != "mxfp4" and kind != "nvfp4" else (quant_mxfp4(y)[1] if kind=="mxfp4" else quant_nvfp4(y)[1]), log)
        rows[kind] = dict(rmse=rmse(x, rec), max_abs=max_abs(x, rec),
                          outlier_rmse=rmse(y, rec2), outlier_max=max_abs(y, rec2),
                          bytes=int(nbytes), bits=bits_per_value(kind))
    return rows


def model_cast(log):
    model, tok = load_merged_scribe()
    bill, total = param_bill(model)
    by = {}
    for _n, n, kind, _sh, _dt in bill:
        by[kind] = by.get(kind, 0) + n
    log("== param-bill ==")
    for k in ("embed", "head", "linear", "norm", "other"):
        log(f"params {k} {by.get(k, 0)}  frac {by.get(k, 0)/total:.4f}")
    log(f"params total {total}  fp32_bytes {total * 4}")
    train, test = calib_and_eval_rows()
    eval_batches = conversation_ids(tok, test)
    probe = probe_text(tok)
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        ref = model(**ids).logits.float().clone()
    ppl0, ntok = perplexity(model, eval_batches)
    log(f"== fp32-baseline ==")
    log(f"ppl {ppl0:.4f}  tokens {ntok}")
    fp32_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    drop(model)
    rows = {"fp32": dict(ppl=ppl0, ntok=ntok, logit_max=0.0, logit_rmse=0.0, agree=1.0,
                         packed_linear=by.get("linear", 0) * 4, n_linear=None)}
    for kind in ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "mxfp4", "nvfp4"):
        model, tok = load_merged_scribe()
        n, nbytes, wrmse, count = apply_roundtrip_fp(model, kind, skip=SKIP_HEAD)
        ppl, _ = perplexity(model, eval_batches)
        gap, gr, agr = logit_gap(model, ref, tok, probe)
        rest = stored_rest_bytes(model, SKIP_HEAD, nbytes)
        log(f"== {kind} ==")
        log(f"layers {n}  weight_rmse {wrmse:.6f}  packed {nbytes}  rest_plus_packed {rest}  "
            f"ppl {ppl:.4f}  logit_max {gap:.6f}  logit_rmse {gr:.6f}  argmax {agr:.4f}")
        rows[kind] = dict(ppl=ppl, weight_rmse=wrmse, packed=nbytes, total_stored=rest,
                          logit_max=gap, logit_rmse=gr, agree=agr, layers=n, count=count)
        drop(model)
    return dict(bill=by, total=total, kinds=rows, ppl_fp32=ppl0)


def main():
    t = cached("fp_tensors", tensor_suite)
    m = cached("fp_model", model_cast)
    return dict(tensors=t, model=m)


if __name__ == "__main__":
    main()

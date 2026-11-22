"""GPTQ and AWQ on a single layer, then on the merged Scribe body."""
from common import *
from kiln.quant import awq_linear, awq_model, collect_act_scales, collect_hessians, gptq_linear, gptq_model
from kiln.quant.int8_from_scratch import roundtrip_int


def _batches(tok, rows):
    return conversation_ids(tok, rows)


def layer_demo(log):
    """Unit check: GPTQ and AWQ on one MLP up-projection, against RTN."""
    model, tok = load_merged_scribe()
    train, _ = calib_and_eval_rows()
    batches = _batches(tok, train)
    # Identify a mid-sized body layer.
    target = None
    for name, mod in iter_linears(model, skip=SKIP_HEAD):
        if "dense_h_to_4h" in name and ".2." in name:
            target = name
            W = mod.weight.data.cpu().clone()
            break
    if target is None:
        name, mod = next(iter_linears(model, skip=SKIP_HEAD))
        target, W = name, mod.weight.data.cpu().clone()
    log("== layer-demo ==")
    log(f"target {target}  shape {tuple(W.shape)}")

    def pred(n, _m):
        return n == target

    H = collect_hessians(model, batches, linear_pred=pred)
    acts = collect_act_scales(model, batches, pred=pred)
    Hs = H[target]
    a = acts[target]
    log(f"hessian trace {Hs.trace().item():.4f}  cond_est { (Hs.diagonal().max() / Hs.diagonal().clamp(min=1e-8).min()).item():.2f}")
    rtn, _ = roundtrip_int(W, bits=4, symmetric=True, axis=1, group=None)
    # Per-group RTN, the usual GPTQ / AWQ baseline.
    rtn_g, _ = roundtrip_int(W, bits=4, symmetric=True, axis=1, group=128)
    Q = gptq_linear(W, Hs, bits=4, group=128, symmetric=True)
    A, aerr = awq_linear(W, a, bits=4, group=128, ngrid=20, symmetric=True)
    def hess_mse(rec):
        D = (W.float() - rec.float())
        return float((D @ Hs @ D.T).trace() / max(D.numel(), 1))
    tensor_report("rtn_channel", W, rtn, W.numel() // 2, log)
    tensor_report("rtn_g128", W, rtn_g, W.numel() // 2, log)
    tensor_report("gptq_g128", W, Q, W.numel() // 2, log)
    tensor_report("awq_g128", W, A, W.numel() // 2, log)
    log(f"awq search_err {aerr:.8f}")
    log(f"hess_mse rtn_channel {hess_mse(rtn):.6f}  rtn_g128 {hess_mse(rtn_g):.6f}  "
        f"gptq_g128 {hess_mse(Q):.6f}  awq_g128 {hess_mse(A):.6f}")
    drop(model)
    return dict(target=target, shape=list(W.shape),
                rtn_rmse=rmse(W, rtn), rtn_g_rmse=rmse(W, rtn_g),
                gptq_rmse=rmse(W, Q), awq_rmse=rmse(W, A), awq_search_err=aerr,
                H_trace=float(Hs.trace()),
                rtn_max=max_abs(W, rtn), gptq_max=max_abs(W, Q), awq_max=max_abs(W, A),
                rtn_hess=hess_mse(rtn), rtn_g_hess=hess_mse(rtn_g),
                gptq_hess=hess_mse(Q), awq_hess=hess_mse(A))


def model_methods(log):
    model, tok = load_merged_scribe()
    train, test = calib_and_eval_rows()
    calib = _batches(tok, train)
    ev = _batches(tok, test)
    probe = probe_text(tok)
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        ref = model(**ids).logits.float().clone()
    ppl0, _ = perplexity(model, ev)
    log(f"== gptq-awq-ref ==")
    log(f"ppl {ppl0:.4f}")

    log("collecting Hessians and activation scales")
    H = collect_hessians(model, calib, linear_pred=lambda n, m: not skip_module(n, SKIP_HEAD))
    acts = collect_act_scales(model, calib, pred=lambda n, m: not skip_module(n, SKIP_HEAD))
    log(f"hooked {len(H)} hessians  {len(acts)} act-scales")
    # Persist so zoo.py can reuse them without another forward sweep.
    cache = ROOT / "ch53" / "calib_stats.pt"
    torch.save({"H": {k: v.cpu() for k, v in H.items()},
                "acts": {k: v.cpu() for k, v in acts.items()}}, cache)
    drop(model)

    rows = {"fp32": dict(ppl=ppl0)}
    # RTN group-128, GPTQ, AWQ.
    def run(tag, applicator):
        model, tok = load_merged_scribe()
        n = applicator(model)
        # packed bytes: 4-bit body linears + fp32 leftovers
        packed = 0
        count = 0
        for name, mod in iter_linears(model, skip=SKIP_HEAD):
            packed += math.ceil(mod.weight.numel() / 2) + 2 * mod.weight.shape[0]  # rough, codes + fp16 scale/row-group
            count += mod.weight.numel()
        ppl, _ = perplexity(model, ev)
        gap, gr, agr = logit_gap(model, ref, tok, probe)
        total = stored_rest_bytes(model, SKIP_HEAD, packed)
        log(f"== {tag} ==")
        log(f"layers {n}  packed {packed}  total_stored {total}  ppl {ppl:.4f}  "
            f"logit_max {gap:.6f}  argmax {agr:.4f}")
        drop(model)
        return dict(ppl=ppl, packed=packed, total_stored=total, logit_max=gap,
                    logit_rmse=gr, agree=agr, layers=n)

    def rtn(model):
        n, _, _, _ = apply_roundtrip_int(model, bits=4, symmetric=True, axis=1, group=128, skip=SKIP_HEAD)
        return n

    def gptq(model):
        return gptq_model(model, H, bits=4, group=128, symmetric=True, skip=SKIP_HEAD)

    def awq(model):
        n, err = awq_model(model, acts, bits=4, group=128, ngrid=20, skip=SKIP_HEAD)
        log(f"awq mean_search_err {err:.8f}")
        return n

    rows["rtn_int4_g128"] = run("rtn_int4_g128", rtn)
    rows["gptq_int4_g128"] = run("gptq_int4_g128", gptq)
    rows["awq_int4_g128"] = run("awq_int4_g128", awq)
    return rows


def main():
    d = cached("gptq_awq_layer", layer_demo)
    m = cached("gptq_awq_model", model_methods)
    return dict(layer=d, model=m)


if __name__ == "__main__":
    main()

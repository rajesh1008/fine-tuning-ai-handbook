"""8-bit weight maps on Scribe, and an LLM.int8()-style mixed matmul on real activations."""
from common import *
from kiln.quant.int8_from_scratch import naive_int8_matmul, quant_int8_matmul


def weight_only_int8(log):
    model, tok = load_merged_scribe()
    train, test = calib_and_eval_rows()
    eval_batches = conversation_ids(tok, test)
    probe = probe_text(tok)
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        ref = model(**ids).logits.float().clone()
    ppl0, _ = perplexity(model, eval_batches)
    log(f"== int8-fp32-ref ==")
    log(f"ppl {ppl0:.4f}")
    fp32_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    drop(model)
    rows = {"fp32": dict(ppl=ppl0)}
    cfgs = [
        ("int8_tensor", dict(bits=8, symmetric=True, axis=None, group=None)),
        ("int8_channel", dict(bits=8, symmetric=True, axis=1, group=None)),
        ("int8_g64", dict(bits=8, symmetric=True, axis=1, group=64)),
        ("int8_g128", dict(bits=8, symmetric=True, axis=1, group=128)),
        ("int8_asy_tensor", dict(bits=8, symmetric=False, axis=None, group=None)),
    ]
    for name, kw in cfgs:
        model, tok = load_merged_scribe()
        n, nbytes, wrmse, count = apply_roundtrip_int(model, skip=SKIP_HEAD, **kw)
        ppl, _ = perplexity(model, eval_batches)
        gap, gr, agr = logit_gap(model, ref, tok, probe)
        rest = stored_rest_bytes(model, SKIP_HEAD, nbytes)
        log(f"== {name} ==")
        log(f"layers {n}  weight_rmse {wrmse:.6f}  packed {nbytes}  total_stored {rest}  "
            f"ppl {ppl:.4f}  logit_max {gap:.6f}  argmax {agr:.4f}")
        rows[name] = dict(ppl=ppl, weight_rmse=wrmse, packed=nbytes, total_stored=rest,
                          logit_max=gap, logit_rmse=gr, agree=agr, layers=n)
        drop(model)
    return rows


def outlier_probe(log):
    """Count activation outliers on calibration prompts, and compare mixed vs naive int8 matmul."""
    model, tok = load_merged_scribe()
    train, _ = calib_and_eval_rows()
    batches = conversation_ids(tok, train)
    hooks, stats = [], {}

    def make(name, mod):
        def hook(_m, inp, _out):
            x = inp[0].detach().float()
            W = mod.weight.data
            x2 = x.reshape(-1, x.shape[-1])
            rec, n_out, n_col = quant_int8_matmul(x2, W, threshold=6.0)
            naive = naive_int8_matmul(x2, W)
            ref = x2 @ W.T
            rec_err = (rec - ref).pow(2).mean().sqrt().item()
            naive_err = (naive - ref).pow(2).mean().sqrt().item()
            amax = x2.abs().amax().item()
            frac = n_out / max(n_col, 1)
            recs = stats.setdefault(name, [])
            recs.append(dict(n_out=n_out, n_col=n_col, frac=frac, amax=amax,
                             mixed_rmse=rec_err, naive_rmse=naive_err))
        return hook

    for name, mod in iter_linears(model, skip=SKIP_HEAD):
        hooks.append(mod.register_forward_hook(make(name, mod)))
    model.eval()
    with torch.no_grad():
        for ids in batches:
            _ = model(ids)
    for h in hooks:
        h.remove()
    log("== outliers ==")
    summary = {}
    tot_out = tot_col = 0
    mixed_acc = naive_acc = 0.0
    n = 0
    for name, recs in stats.items():
        n_out = sum(r["n_out"] for r in recs) / len(recs)
        n_col = recs[0]["n_col"]
        amax = max(r["amax"] for r in recs)
        mixed = sum(r["mixed_rmse"] for r in recs) / len(recs)
        naive = sum(r["naive_rmse"] for r in recs) / len(recs)
        frac = n_out / n_col
        log(f"{name}  cols {n_col}  mean_outliers {n_out:.2f}  frac {frac:.4f}  "
            f"amax {amax:.3f}  mixed_rmse {mixed:.6f}  naive_rmse {naive:.6f}")
        summary[name] = dict(cols=n_col, mean_outliers=n_out, frac=frac, amax=amax,
                             mixed_rmse=mixed, naive_rmse=naive)
        tot_out += n_out
        tot_col += n_col
        mixed_acc += mixed
        naive_acc += naive
        n += 1
    log(f"all-layers  mean_outlier_frac {tot_out / max(tot_col, 1):.4f}  "
        f"mean_mixed_rmse {mixed_acc / max(n, 1):.6f}  mean_naive_rmse {naive_acc / max(n, 1):.6f}")
    drop(model)
    return dict(layers=summary, mean_frac=tot_out / max(tot_col, 1),
                mean_mixed=mixed_acc / max(n, 1), mean_naive=naive_acc / max(n, 1))


def main():
    w = cached("int8_weights", weight_only_int8)
    o = cached("int8_outliers", outlier_probe)
    return dict(weights=w, outliers=o)


if __name__ == "__main__":
    main()

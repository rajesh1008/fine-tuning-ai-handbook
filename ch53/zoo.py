"""The format zoo: bits, storage, perplexity, logit gap, and Scribe grades."""
from common import *
from kiln.quant import awq_model, collect_act_scales, collect_hessians, gptq_model
from kiln.quant.formats import bits_per_value
from kiln.quant.int8_from_scratch import roundtrip_int


def _ref(model, tok, ev, probe):
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        ref = model(**ids).logits.float().clone()
    ppl, ntok = perplexity(model, ev)
    return ref, ppl, ntok


def _grade(model, tok, test, log, do_grade):
    if not do_grade:
        return None
    s, _outs = evaluate_scribe(model, tok, test, log)
    return s


def run_one(log, tag, applicator, ev, test, probe, ref, total_params, do_grade=True):
    model, tok = load_merged_scribe()
    extra = applicator(model) or {}
    # Packed bytes of quantised linears + fp32 leftovers.
    packed = extra.get("packed")
    if packed is None:
        packed = 0
        for name, mod in iter_linears(model, skip=extra.get("skip", SKIP_HEAD)):
            packed += math.ceil(mod.weight.numel() * extra.get("bits", 4) / 8)
        packed += extra.get("scale_bytes", 0)
    skip = extra.get("skip", SKIP_HEAD)
    total_stored = stored_rest_bytes(model, skip, packed)
    ppl, ntok = perplexity(model, ev)
    gap, gr, agr = logit_gap(model, ref, tok, probe)
    bpw = 8 * total_stored / total_params
    log(f"== zoo {tag} ==")
    log(f"ppl {ppl:.4f}  packed {int(packed)}  total_stored {int(total_stored)}  "
        f"bpw {bpw:.3f}  logit_max {gap:.6f}  logit_rmse {gr:.6f}  argmax {agr:.4f}")
    grades = _grade(model, tok, test, log, do_grade)
    if grades:
        log(f"scribe {tag}  format {grades['format']}  all {grades['all']}  stopped {grades['stopped']}")
    drop(model)
    row = dict(ppl=ppl, packed=int(packed), total_stored=int(total_stored), bpw=bpw,
               logit_max=gap, logit_rmse=gr, agree=agr, ntok=ntok)
    if grades:
        row.update(format=grades["format"], all=grades["all"], stopped=grades["stopped"],
                   S=grades.get("S"), O=grades.get("O"), A=grades.get("A"), P=grades.get("P"),
                   mean_new_tokens=grades.get("mean_new_tokens"))
    row.update({k: v for k, v in extra.items() if k in ("layers", "weight_rmse", "bits")})
    return row


def main():
    def work(log):
        model, tok = load_merged_scribe()
        _bill, total_params = param_bill(model)
        train, test = calib_and_eval_rows()
        ev = conversation_ids(tok, test)
        calib = conversation_ids(tok, train)
        probe = probe_text(tok)
        ref, ppl0, ntok = _ref(model, tok, ev, probe)
        log("== zoo fp32 ==")
        log(f"ppl {ppl0:.4f}  tokens {ntok}  params {total_params}  fp32_bytes {total_params * 4}")
        s0, _ = evaluate_scribe(model, tok, test, log)
        log(f"scribe fp32  format {s0['format']}  all {s0['all']}  stopped {s0['stopped']}")
        rows = {"fp32": dict(ppl=ppl0, packed=total_params * 4, total_stored=total_params * 4,
                             bpw=32.0, logit_max=0.0, logit_rmse=0.0, agree=1.0, ntok=ntok,
                             format=s0["format"], all=s0["all"], stopped=s0["stopped"],
                             S=s0.get("S"), O=s0.get("O"), A=s0.get("A"), P=s0.get("P"),
                             mean_new_tokens=s0.get("mean_new_tokens"))}
        drop(model)

        cache = ROOT / "ch53" / "calib_stats.pt"
        if cache.exists():
            blob = torch.load(cache, map_location="cpu", weights_only=False)
            H, acts = blob["H"], blob["acts"]
            log(f"loaded calib stats  hessians {len(H)}  acts {len(acts)}")
        else:
            model, tok = load_merged_scribe()
            H = collect_hessians(model, calib, linear_pred=lambda n, m: not skip_module(n, SKIP_HEAD))
            acts = collect_act_scales(model, calib, pred=lambda n, m: not skip_module(n, SKIP_HEAD))
            torch.save({"H": {k: v.cpu() for k, v in H.items()},
                        "acts": {k: v.cpu() for k, v in acts.items()}}, cache)
            drop(model)
            log(f"collected calib stats  hessians {len(H)}  acts {len(acts)}")

        def pack_int(bits, axis, group, symmetric=True, skip=SKIP_HEAD, broken=False):
            def app(model):
                n, nbytes, wrmse, count = apply_roundtrip_int(
                    model, bits=bits, symmetric=symmetric, axis=axis, group=group,
                    skip=skip, broken=broken)
                return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=bits, skip=skip)
            return app

        def pack_fp(kind):
            def app(model):
                n, nbytes, wrmse, count = apply_roundtrip_fp(model, kind, skip=SKIP_HEAD)
                return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=bits_per_value(kind), skip=SKIP_HEAD)
            return app

        def pack_nf4():
            def app(model):
                n, nbytes, wrmse, count = apply_nf4(model, block=64, double=True, skip=SKIP_HEAD)
                return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=4, skip=SKIP_HEAD)
            return app

        def pack_q40():
            def app(model):
                n, nbytes, wrmse, count = apply_q4_0(model, skip=SKIP_HEAD)
                return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=4, skip=SKIP_HEAD)
            return app

        def pack_gptq():
            def app(model):
                n = gptq_model(model, H, bits=4, group=128, symmetric=True, skip=SKIP_HEAD)
                packed = 0
                for _name, mod in iter_linears(model, skip=SKIP_HEAD):
                    packed += math.ceil(mod.weight.numel() / 2) + 2 * mod.weight.shape[0]
                return dict(packed=packed, layers=n, bits=4, skip=SKIP_HEAD)
            return app

        def pack_awq():
            def app(model):
                n, err = awq_model(model, acts, bits=4, group=128, ngrid=20, skip=SKIP_HEAD)
                packed = 0
                for _name, mod in iter_linears(model, skip=SKIP_HEAD):
                    packed += math.ceil(mod.weight.numel() / 2) + 2 * mod.weight.shape[0]
                return dict(packed=packed, layers=n, bits=4, skip=SKIP_HEAD, awq_err=err)
            return app

        def pack_ternary():
            def app(model):
                def fn(_n, W):
                    scale = W.abs().mean().clamp(min=1e-5)
                    q = (W / scale).round().clamp(-1, 1)
                    rec = q * scale
                    # log2(3) ~ 1.585 bits, plus one fp16 scale per tensor
                    nbytes = math.ceil(W.numel() * math.log2(3) / 8) + 2
                    return rec, nbytes
                n, nbytes, wrmse, count = apply_weight_fn(model, fn, skip=SKIP_HEAD)
                return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=math.log2(3), skip=SKIP_HEAD)
            return app

        # Full grades for the methods the chapter discusses at length.
        plan = [
            ("fp16", pack_fp("fp16"), True),
            ("bf16", pack_fp("bf16"), True),
            ("fp8_e4m3", pack_fp("fp8_e4m3"), True),
            ("fp8_e5m2", pack_fp("fp8_e5m2"), True),
            ("mxfp4", pack_fp("mxfp4"), True),
            ("nvfp4", pack_fp("nvfp4"), True),
            ("int8_channel", pack_int(8, 1, None), True),
            ("int8_g64", pack_int(8, 1, 64), True),
            ("int4_tensor", pack_int(4, None, None), True),
            ("int4_channel", pack_int(4, 1, None), True),
            ("int4_g32", pack_int(4, 1, 32), True),
            ("int4_g64", pack_int(4, 1, 64), True),
            ("int4_g128", pack_int(4, 1, 128), True),
            ("int4_asy_g64", pack_int(4, 1, 64, symmetric=False), True),
            ("nf4_dq", pack_nf4(), True),
            ("q4_0", pack_q40(), True),
            ("gptq_int4_g128", pack_gptq(), True),
            ("awq_int4_g128", pack_awq(), True),
            ("ternary_ptq", pack_ternary(), True),
        ]
        for tag, app, grade in plan:
            rows[tag] = run_one(log, tag, app, ev, test, probe, ref, total_params, do_grade=grade)
        return dict(params=total_params, rows=rows)

    return cached("zoo", work)


if __name__ == "__main__":
    main()

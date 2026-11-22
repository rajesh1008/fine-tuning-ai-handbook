"""Failure injection: an asymmetric INT4 dequant that adds the zero-point instead of subtracting it."""
from common import *
from zoo import _ref, run_one


def main():
    def work(log):
        model, tok = load_merged_scribe()
        _bill, total_params = param_bill(model)
        train, test = calib_and_eval_rows()
        ev = conversation_ids(tok, test)
        probe = probe_text(tok)
        ref, ppl0, ntok = _ref(model, tok, ev, probe)
        log("== inject-ref ==")
        log(f"ppl {ppl0:.4f}")
        s0, _ = evaluate_scribe(model, tok, test, log)
        log(f"scribe fp32  format {s0['format']}  all {s0['all']}  stopped {s0['stopped']}")
        drop(model)

        def correct(model):
            n, nbytes, wrmse, count = apply_roundtrip_int(
                model, bits=4, symmetric=False, axis=1, group=64, skip=SKIP_HEAD, broken=False)
            return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=4, skip=SKIP_HEAD)

        def broken(model):
            n, nbytes, wrmse, count = apply_roundtrip_int(
                model, bits=4, symmetric=False, axis=1, group=64, skip=SKIP_HEAD, broken=True)
            return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=4, skip=SKIP_HEAD)

        ok = run_one(log, "int4_asy_g64_ok", correct, ev, test, probe, ref, total_params, True)
        bad = run_one(log, "int4_asy_g64_broken", broken, ev, test, probe, ref, total_params, True)
        log("== inject-delta ==")
        log(f"ppl_ok {ok['ppl']:.4f}  ppl_broken {bad['ppl']:.4f}  "
            f"format_ok {ok.get('format')}  format_broken {bad.get('format')}  "
            f"all_ok {ok.get('all')}  all_broken {bad.get('all')}  "
            f"weight_rmse_ok {ok.get('weight_rmse')}  weight_rmse_broken {bad.get('weight_rmse')}  "
            f"logit_max_ok {ok['logit_max']:.6f}  logit_max_broken {bad['logit_max']:.6f}")
        return dict(fp32_ppl=ppl0, fp32_format=s0["format"], fp32_all=s0["all"], ok=ok, broken=bad)

    return cached("inject", work)


if __name__ == "__main__":
    main()

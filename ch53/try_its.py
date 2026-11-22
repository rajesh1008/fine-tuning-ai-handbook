"""Three scripted variations: quantise the head, requantise a second time, tighter groups."""
from common import *
from zoo import _ref, run_one


def main():
    def work(log):
        model, tok = load_merged_scribe()
        _bill, total_params = param_bill(model)
        _train, test = calib_and_eval_rows()
        ev = conversation_ids(tok, test)
        probe = probe_text(tok)
        ref, ppl0, _ = _ref(model, tok, ev, probe)
        log(f"== try-ref ==\nppl {ppl0:.4f}")
        drop(model)

        def int4(skip, twice=False, group=64):
            def app(model):
                n, nbytes, wrmse, count = apply_roundtrip_int(
                    model, bits=4, symmetric=True, axis=1, group=group, skip=skip)
                if twice:
                    # A second RTN pass on the already-quantised weights, the Chapter 22 lesson.
                    n2, nbytes2, wrmse2, count2 = apply_roundtrip_int(
                        model, bits=4, symmetric=True, axis=1, group=group, skip=skip)
                    return dict(packed=nbytes2, layers=n2, weight_rmse=wrmse2, bits=4, skip=skip)
                return dict(packed=nbytes, layers=n, weight_rmse=wrmse, bits=4, skip=skip)
            return app

        rows = {}
        rows["int4_g64_skip_head"] = run_one(
            log, "try_int4_g64_skip_head", int4(SKIP_HEAD), ev, test, probe, ref, total_params, True)
        rows["int4_g64_with_head"] = run_one(
            log, "try_int4_g64_with_head", int4(()), ev, test, probe, ref, total_params, True)
        rows["int4_g64_requant"] = run_one(
            log, "try_int4_g64_requant", int4(SKIP_HEAD, twice=True), ev, test, probe, ref, total_params, True)
        rows["int4_g16_skip_head"] = run_one(
            log, "try_int4_g16_skip_head", int4(SKIP_HEAD, group=16), ev, test, probe, ref, total_params, True)
        log("== try-its-summary ==")
        for k, v in rows.items():
            log(f"{k}  ppl {v['ppl']:.4f}  format {v.get('format')}  all {v.get('all')}  "
                f"bpw {v['bpw']:.3f}  logit_max {v['logit_max']:.6f}")
        return rows

    return cached("try_its", work)


if __name__ == "__main__":
    main()

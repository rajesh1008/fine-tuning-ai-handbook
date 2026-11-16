"""Measure the memory bill of one Scribe step and check it against the calculator."""
from common import *
from kiln.train.hparams import state_bytes

SEQ, BATCH = 192, 4


def classify_print(log, tag, led):
    cats = " ".join(f"{k}={v/MI:.2f}MiB" for k, v in sorted(led["cats"].items(), key=lambda kv: -kv[1]))
    log(f"{tag}  saved {led['bytes']/MI:.3f} MiB  tensors {led['n_tensors']}  {cats}")


def run_one(log, checkpoint, seq=SEQ, batch=BATCH, seed=0, dtype=torch.float32, tag=""):
    torch.manual_seed(seed)
    model, tok = clone_base(dtype)
    batch_t = synthetic_batch(tok, batch, seq, seed=seed)
    # drop grads from any previous accidental state
    loss, led, gbytes, pbytes = measure_step(model, tok, batch_t, checkpoint=checkpoint)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.999))
    opt.step()  # populate moments (grads exist from backward)
    obytes = state_bytes(opt)
    classify_print(log, f"  {tag}ckpt={checkpoint}", led)
    log(f"  {tag}weights {pbytes/MI:.3f} MiB  grads {gbytes/MI:.3f} MiB  "
        f"optimiser {obytes/MI:.3f} MiB  loss {loss:.4f}  rss_peak {rss_mb():.1f} MiB")
    measured = dict(weights=pbytes, grads=gbytes, optimiser=obytes, activations=led["bytes"])
    pred = for_model(SPEC, seq=seq, batch=batch, param_dtype="fp32" if dtype==torch.float32 else "bf16",
                     mixed=False, checkpointing=checkpoint, flash=False, fused_ce=False,
                     overhead=0.0)
    # Compare the raw components, no 10% overhead: overhead is a planning margin.
    err = compare(pred["bytes"], measured)
    for k, e in err.items():
        if k.startswith("total"):
            continue
        log(f"  {tag}check {k:12s}  pred {e['predicted']/MI:.3f}  meas {e['measured']/MI:.3f}  "
            f"rel_err {e['rel_err']:.3f}")
    out = dict(loss=loss, measured=measured, predicted=pred["bytes"], cats=led["cats"],
               n_tensors=led["n_tensors"], rss_mb=rss_mb(), seq=seq, batch=batch,
               checkpoint=checkpoint, rel={k: e["rel_err"] for k, e in err.items()})
    del model, opt
    return out


def main():
    def body(log):
        log("== memory-breakdown ==")
        log(f"model {BASE}  params {SPEC.params:,}  hidden {SPEC.hidden}  "
            f"layers {SPEC.layers}  heads {SPEC.heads}  vocab {SPEC.vocab}")
        no = run_one(log, False, tag="full ")
        yes = run_one(log, True, tag="ckpt ")
        drop = no["measured"]["activations"] - yes["measured"]["activations"]
        ratio = yes["measured"]["activations"] / max(1, no["measured"]["activations"])
        log(f"activation drop {drop/MI:.3f} MiB  ckpt/full ratio {ratio:.3f}")
        # A real Scribe micro-batch, so the chapter can quote a production-shaped number too.
        log("== scribe-batch ==")
        model, tok = clone_base()
        batch_t, rows = one_batch(tok, n=BATCH, max_length=SEQ)
        L = batch_t["input_ids"].shape
        log(f"scribe microbatch shape {tuple(L)}  mean_len {sum(len(r['input_ids']) for r in rows)/len(rows):.1f}")
        loss, led, gbytes, pbytes = measure_step(model, tok, batch_t, checkpoint=False)
        classify_print(log, "  scribe full", led)
        loss_c, led_c, _, _ = measure_step(clone_base()[0], tok, batch_t, checkpoint=True)
        classify_print(log, "  scribe ckpt", led_c)
        log(f"  scribe losses full {loss:.4f}  ckpt {loss_c:.4f}")
        return dict(full=no, ckpt=yes, drop_mi=drop/MI, ratio=ratio,
                    scribe=dict(shape=list(L), full_act=led["bytes"], ckpt_act=led_c["bytes"],
                                full_cats=led["cats"], ckpt_cats=led_c["cats"],
                                loss_full=loss, loss_ckpt=loss_c))
    cached("memory", body)


if __name__ == "__main__":
    main()

"""Compare fp32, bf16 and a simulated fp8 storage bill on one Scribe step, then train."""
from common import *
from kiln.train.hparams import state_bytes


def fp8_roundtrip(W):
    q = W.detach().to(torch.float8_e4m3fn)
    rec = q.to(torch.float32)
    err = (W.float() - rec).pow(2).mean().sqrt().item()
    mx = (W.float() - rec).abs().max().item()
    return q.numel() * q.element_size(), err, mx


def bill_for(model, opt, acts):
    return dict(weights=param_bytes(model), grads=grad_bytes(model),
                optimiser=state_bytes(opt) if opt is not None else 0, activations=acts)


def step_dtype(log, dtype, tag, seq=192, batch=4, mixed_master=False):
    torch.manual_seed(0)
    model, tok = clone_base(dtype)
    batch_t = synthetic_batch(tok, batch, seq)
    loss, led, gbytes, pbytes = measure_step(model, tok, batch_t, checkpoint=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if mixed_master:
        # fp32 master copy + AdamW on the master; apply the update back in dtype.
        masters = [p.detach().float().clone().requires_grad_(True) for p in params]
        opt = torch.optim.AdamW(masters, lr=LR, weight_decay=0.0)
        for m, p in zip(masters, params):
            if p.grad is not None:
                m.grad = p.grad.detach().float()
        opt.step()
        with torch.no_grad():
            for p, m in zip(params, masters):
                p.copy_(m.to(dtype=p.dtype))
        obytes = state_bytes(opt) + sum(tensor_bytes(m) for m in masters)
        tag = tag + "+master"
    else:
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        opt.step()
        obytes = state_bytes(opt)
    log(f"{tag}  dtype {str(dtype).replace('torch.','')}  weights {pbytes/MI:.3f}  grads {gbytes/MI:.3f}  "
        f"optimiser {obytes/MI:.3f}  acts {led['bytes']/MI:.3f}  loss {loss:.4f}")
    return dict(weights=pbytes, grads=gbytes, optimiser=obytes, activations=led["bytes"],
                loss=loss, cats=led["cats"], mixed_master=mixed_master)


def train_dtype(log, dtype, steps=STEPS, tag="fp32"):
    torch.manual_seed(0)
    model, tok = clone_base(dtype)
    convs = [scribe.messages(e) for e in TRAIN[:512]]
    ds = sft.dataset(tok, convs)
    # The Chapter 16 loop is fp32-centric; keep the same recipe and let the
    # model parameters stay in `dtype`.
    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=steps, mb=MB, accum=ACCUM, lr=LR, warmup=WARM,
        sched="cosine", seed=0, optim="adamw")
    log(f"{tag}  steps {steps}  secs {secs:.1f}  final_loss {hist[-1]['loss']:.4f}  "
        f"weights {param_bytes(model)/MI:.3f}  opt {state_bytes(opt)/MI:.3f}")
    return dict(hist=[{k: (float(v) if isinstance(v, float) else v) for k, v in r.items()} for r in hist],
                secs=secs, final_loss=hist[-1]["loss"],
                weights=param_bytes(model), optimiser=state_bytes(opt))



def train_mixed(log, steps=STEPS):
    """bf16 weights for the forward, fp32 masters and AdamW moments for the update."""
    torch.manual_seed(0)
    model, tok = clone_base(torch.bfloat16)
    convs = [scribe.messages(e) for e in TRAIN[:512]]
    ds = sft.dataset(tok, convs)
    # Keep a fp32 master for every parameter; the loop below is the same 60-step recipe.
    masters = [p.detach().float().clone().requires_grad_(True) for p in model.parameters()]
    opt = torch.optim.AdamW(masters, lr=LR, weight_decay=0.0, betas=(0.9, 0.999))
    from kiln.train.hparams import cycle, collate, lr_at, apply_lr, scaled_loss, token_losses
    from torch.utils.data import DataLoader
    import time, random
    random.seed(0); torch.manual_seed(0)
    g = torch.Generator(); g.manual_seed(0)
    loader = DataLoader(ds, batch_size=MB, shuffle=True, drop_last=True,
                        generator=g, collate_fn=lambda rows: collate(rows, tok.pad_token_id))
    batches = cycle(loader)
    hist, t0 = [], time.time()
    model.train()
    for step in range(steps):
        apply_lr(opt, lr_at(step, steps, LR, WARM, "cosine"))
        opt.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.grad = None
        parts = []
        for _ in range(ACCUM):
            parts.append(token_losses(model, next(batches)))
        loss, raw, denom = scaled_loss(parts, "token")
        loss.backward()
        for m, p in zip(masters, model.parameters()):
            m.grad = None if p.grad is None else p.grad.detach().float()
        opt.step()
        with torch.no_grad():
            for p, m in zip(model.parameters(), masters):
                p.copy_(m.to(dtype=torch.bfloat16))
        rec = dict(step=step+1, loss=float(loss.detach()), lr=opt.param_groups[0]["lr"])
        if (step+1) % 8 == 0 or step == 0 or step+1 == steps:
            hist.append(rec)
            log(f"  mixed step {rec['step']}  loss {rec['loss']:.4f}  lr {rec['lr']:.2e}")
    secs = time.time()-t0
    finite = all(torch.isfinite(p).all() for p in model.parameters())
    log(f"bf16+master  steps {steps}  secs {secs:.1f}  final_loss {hist[-1]['loss']:.4f}  finite {finite}")
    return dict(hist=hist, secs=secs, final_loss=hist[-1]["loss"], finite=finite)


def main():
    def body(log):
        log("== precision-bills ==")
        fp32 = step_dtype(log, torch.float32, "fp32")
        bf16 = step_dtype(log, torch.bfloat16, "bf16")
        bf16m = step_dtype(log, torch.bfloat16, "bf16", mixed_master=True)
        log("== fp8-sim ==")
        model, tok = clone_base()
        W = model.gpt_neox.layers[0].attention.query_key_value.weight.detach().float()
        nbytes, rmse, mx = fp8_roundtrip(W)
        log(f"fp8 e4m3fn  qkv[0]  stored {nbytes}  fp32 {tensor_bytes(W)}  rmse {rmse:.6f}  max_abs {mx:.6f}")
        packed = sum(p.numel() for p in model.parameters())
        log(f"fp8  all-param storage {packed/MI:.3f} MiB  fp32 {param_bytes(model)/MI:.3f} MiB  "
            f"bf16 {param_bytes(model)/2/MI:.3f} MiB")
        rec = clone_base()[0]
        with torch.no_grad():
            for a, b in zip(rec.parameters(), model.parameters()):
                a.copy_(b.detach().to(torch.float8_e4m3fn).to(torch.float32))
        probe = tok.apply_chat_template(scribe.messages(TEST[0], False),
                                        add_generation_prompt=True, tokenize=False)
        ids = tok(probe, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            d = (model(**ids).logits.float() - rec(**ids).logits.float()).abs().max().item()
        log(f"fp8 dequant vs fp32  max logit diff {d:.4f}")
        log("== train-fp32 ==")
        tr32 = train_dtype(log, torch.float32, tag="fp32")
        log("== train-bf16 ==")
        try:
            tr16 = train_dtype(log, torch.bfloat16, tag="bf16")
        except Exception as e:
            log(f"bf16 train failed: {type(e).__name__}: {e}")
            tr16 = None
        log("== train-bf16-master ==")
        trm = train_mixed(log)
        return dict(fp32=fp32, bf16=bf16, bf16_master=bf16m,
                    fp8=dict(qkv_rmse=rmse, qkv_max=mx, stored_all=packed, logit_gap=d),
                    train_fp32=tr32, train_bf16=tr16, train_bf16_master=trm)
    cached("precision", body)


if __name__ == "__main__":
    main()
